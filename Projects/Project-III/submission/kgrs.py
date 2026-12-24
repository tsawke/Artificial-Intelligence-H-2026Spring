import os
import random
from dataclasses import dataclass
from typing import List

import numpy as np
import torch

try:
    from tqdm import tqdm as _progress
except Exception:
    def _progress(iterator):
        return iterator


def _base_relations():
    return {
        "film.film.star": 0,
        "film.film.genre": 1,
        "film.film.writer": 2,
        "film.film.director": 3,
        "film.film.rating": 4,
        "film.film.language": 5,
        "film.film.country": 6,
    }


@dataclass(frozen=True)
class _TrainSpec:
    # Centralized hyperparameters keep the public KGRS wrapper small.
    batch_size: int = 256
    eval_batch_size: int = 1024
    negative_rate: float = 1.5
    embedding_dim: int = 16
    use_l1: bool = True
    margin: float = 30
    learning_rate: float = 2e-3
    weight_decay: float = 5e-4
    epochs: int = 35
    device_index: int = -1


class _InteractionGraph:
    # Owns all non-neural data preparation: KG parsing, feedback triples,
    # fallback priors, and negative mini-batch sampling.
    def __init__(self, positive, negative, kg_lines, spec: _TrainSpec, base_dir: str):
        self.positive = np.asarray(positive, dtype=np.int64).copy()
        self.negative = np.asarray(negative, dtype=np.int64).copy()
        self.batch_size = spec.batch_size
        self.negative_rate = spec.negative_rate

        self.triples, self.relations, self.entity_count = self._read_kg(kg_lines, base_dir)
        self.user_count = self._max_id(self.positive[:, 0], self.negative[:, 0]) + 1
        self.item_count = self._max_id(self.positive[:, 1], self.negative[:, 1]) + 1
        self.item_prior, self._fallback_order = self._fallback_rank()

        self._shift_users_into_entity_space()
        self.negative_feedback = []
        self._append_feedback_relation()

        self.total_entities = self.entity_count + self.user_count
        self.total_relations = len(self.relations)

    @staticmethod
    def _max_id(first, second):
        if len(first) == 0 and len(second) == 0:
            return -1
        return int(max(np.max(first) if len(first) else -1, np.max(second) if len(second) else -1))

    def _read_kg(self, lines, base_dir):
        # The optional relation2id file is supported for compatibility with
        # packaged submissions, while the default assignment relations are enough.
        relations = _base_relations()
        relation_path = os.path.join(base_dir, "relation2id.txt")
        if os.path.exists(relation_path):
            for raw in open(relation_path, encoding="utf8").readlines():
                fields = raw.replace("\n", "").split("\t")
                if len(fields) == 2:
                    relations[fields[0]] = int(fields[1])

        entities = set()
        triples = []
        for raw in lines:
            fields = raw.strip().split("\t")
            if len(fields) != 3:
                continue
            head = int(fields[0])
            relation = relations[fields[1]]
            tail = int(fields[2])
            triples.append((head, relation, tail))
            entities.add(head)
            entities.add(tail)

        print("number of entities (containing items): %d" % len(entities))
        print("number of relations: %d" % len(relations))
        return triples, relations, max(list(entities)) + 1 if len(entities) > 0 else 0

    def _fallback_rank(self):
        pos_count = np.bincount(self.positive[:, 1], minlength=self.item_count).astype(np.float32)
        neg_count = np.bincount(self.negative[:, 1], minlength=self.item_count).astype(np.float32)
        prior = np.log1p(pos_count) - np.log1p(neg_count)
        return prior, list(np.argsort(prior)[::-1])

    def _shift_users_into_entity_space(self):
        # Users are appended after original KG entities so item and entity ids
        # keep their original meaning.
        self.entity_count = max(self.item_count, self.entity_count)
        if len(self.positive):
            self.positive[:, 0] += self.entity_count
        if len(self.negative):
            self.negative[:, 0] += self.entity_count

    def _append_feedback_relation(self):
        # Positive interactions become graph facts; known negatives seed the
        # corrupted-triple pool used by the margin ranking objective.
        feedback_id = max([self.relations[key] for key in self.relations]) + 1
        self.relations["feedback_recsys"] = feedback_id
        for user, item, _ in self.positive:
            self.triples.append((user, feedback_id, item))
        for user, item, _ in self.negative:
            self.negative_feedback.append((user, feedback_id, item))

    def fallback_scores(self, items):
        # Cold-start CTR path: known items get a count-based prior, unknown
        # items stay at a neutral zero score.
        items = np.asarray(items, dtype=np.int64)
        scores = np.zeros(len(items), dtype=np.float32)
        known = (0 <= items) & (items < self.item_count)
        scores[known] = self.item_prior[items[known]]
        return scores

    def fallback_items(self, seen_items, k):
        chosen = []
        blocked = set(seen_items)
        for item in self._fallback_order:
            item = int(item)
            if item not in blocked:
                chosen.append(item)
                if len(chosen) >= k:
                    break
        return chosen

    def observed_items_and_likes(self):
        liked = {}
        all_rows = np.concatenate([self.positive, self.negative], axis=0)
        for user, item, _ in self.positive:
            original_user = user - self.entity_count
            if original_user not in liked:
                liked[original_user] = set()
            liked[original_user].add(item)
        item_list = list(set(all_rows[:, 1]))
        return item_list, liked

    def training_batches(self):
        # Negative sampling mirrors TransE practice: corrupt head or tail while
        # avoiding triples already observed under the same local context.
        positives = [fact for fact in self.triples]
        negatives = [fact for fact in self.negative_feedback]
        hr_to_tail = {}
        rt_to_head = {}

        for fact in positives + negatives:
            if (fact[0], fact[1]) not in hr_to_tail:
                hr_to_tail[(fact[0], fact[1])] = set()
            if (fact[1], fact[2]) not in rt_to_head:
                rt_to_head[(fact[1], fact[2])] = set()
            hr_to_tail[(fact[0], fact[1])].add(fact[2])
            rt_to_head[(fact[1], fact[2])].add(fact[0])

        failed = 0
        failed_limit = len(self.triples) * self.negative_rate
        target_negative_count = len(self.triples) * self.negative_rate

        while len(negatives) < target_negative_count and failed < failed_limit:
            if failed < failed_limit:
                for fact in self.triples:
                    if len(negatives) >= target_negative_count:
                        break
                    if random.random() > 0.5:
                        if fact[0] >= self.entity_count:
                            tail = random.randint(0, self.item_count - 1)
                            while tail in hr_to_tail[(fact[0], fact[1])] and failed < failed_limit:
                                failed += 1
                                tail = random.randint(0, self.item_count - 1)
                        else:
                            tail = random.randint(0, self.entity_count - 1)
                            while tail in hr_to_tail[(fact[0], fact[1])] and failed < failed_limit:
                                failed += 1
                                tail = random.randint(0, self.entity_count - 1)
                        if failed < failed_limit:
                            hr_to_tail[(fact[0], fact[1])].add(tail)
                            negatives.append((fact[0], fact[1], tail))
                    else:
                        if fact[0] >= self.entity_count:
                            head = random.randint(self.entity_count, self.entity_count + self.user_count - 1)
                            while head in rt_to_head[(fact[1], fact[2])] and failed < failed_limit:
                                failed += 1
                                head = random.randint(self.entity_count, self.entity_count + self.user_count - 1)
                        else:
                            head = random.randint(0, self.entity_count - 1)
                            while head in rt_to_head[(fact[1], fact[2])] and failed < failed_limit:
                                failed += 1
                                head = random.randint(0, self.entity_count - 1)
                        if failed < failed_limit:
                            rt_to_head[(fact[1], fact[2])].add(head)
                            negatives.append((head, fact[1], fact[2]))

        random.shuffle(positives)
        random.shuffle(negatives)
        positive_batches = np.array_split(positives, max(1, len(positives) // self.batch_size))
        negative_batches = np.array_split(negatives, len(positive_batches))
        positive_batches = [batch.transpose() for batch in positive_batches]
        negative_batches = [batch.transpose() for batch in negative_batches]
        return [[positive_batches[index], negative_batches[index]] for index in range(len(positive_batches))]


class _TranslationRanker(torch.nn.Module):
    # PyTorch module for TransE scoring and the recommendation-specific
    # feedback relation.
    def __init__(self, graph: _InteractionGraph, spec: _TrainSpec):
        super().__init__()
        self.graph = graph
        self.device = torch.device("cuda:{}".format(spec.device_index)) if spec.device_index >= 0 else torch.device("cpu")
        self.dim = spec.embedding_dim
        self.use_l1 = spec.use_l1
        self.margin = spec.margin
        self.learning_rate = spec.learning_rate
        self.weight_decay = spec.weight_decay
        self.entity_embedding = torch.nn.Embedding(graph.total_entities, self.dim, device=self.device)
        self.relation_embedding = torch.nn.Embedding(graph.total_relations, self.dim, device=self.device)

    def forward(self, head, relation, tail) -> torch.Tensor:
        head_vec = self.entity_embedding(torch.IntTensor(head).to(self.device))
        tail_vec = self.entity_embedding(torch.IntTensor(tail).to(self.device))
        relation_vec = self.relation_embedding(torch.IntTensor(relation).to(self.device))
        delta = torch.subtract(torch.add(head_vec, relation_vec), tail_vec)
        if self.use_l1:
            distance = torch.sum(torch.abs(delta), dim=-1, keepdim=True)
        else:
            distance = torch.sum(torch.square(delta), dim=-1, keepdim=True)
        return -distance

    def batch_loss(self, positive, negative):
        # Pair every positive score in the batch against every negative score.
        pos_score = self.forward(positive[0], positive[1], positive[2])
        neg_score = self.forward(negative[0], negative[1], negative[2])
        pos_matrix = torch.matmul(pos_score, torch.t(torch.ones_like(neg_score)))
        neg_matrix = torch.t(torch.matmul(neg_score, torch.t(torch.ones_like(pos_score))))
        return torch.mean(torch.clamp(torch.add(torch.subtract(neg_matrix, pos_matrix), self.margin), min=0))

    def score_ctr_batches(self, batches: List[np.array]):
        # Start from fallback scores, then overwrite known user-item pairs with
        # learned TransE feedback scores.
        batches = [batch.transpose() for batch in batches if len(batch) > 0]
        outputs = []
        feedback = self.graph.relations["feedback_recsys"]
        for batch in batches:
            users = np.asarray(batch[0], dtype=np.int64)
            items = np.asarray(batch[1], dtype=np.int64)
            batch_scores = self.graph.fallback_scores(items)
            known = (
                (0 <= users)
                & (users < self.graph.user_count)
                & (0 <= items)
                & (items < self.graph.item_count)
            )
            if np.any(known):
                rel = [feedback for _ in range(int(np.sum(known)))]
                score = torch.squeeze(
                    self.forward(users[known] + self.graph.entity_count, rel, items[known]),
                    dim=-1,
                )
                batch_scores[known] = score.cpu().detach().numpy()
            outputs.append(batch_scores)
        return np.concatenate(outputs, axis=0) if len(outputs) > 0 else np.array([], dtype=np.float32)

    def rank_users(self, users: List[int], k: int = 5):
        # Rank observed items for known users and fill any short list through
        # the same fallback prior used for cold-start users.
        item_list, positive_by_user = self.graph.observed_items_and_likes()
        feedback = self.graph.relations["feedback_recsys"]
        result = []
        for user in users:
            if user < 0 or user >= self.graph.user_count:
                result.append(self.graph.fallback_items([], k))
                continue

            head = [user + self.graph.entity_count for _ in range(len(item_list))]
            rel = [feedback for _ in range(len(item_list))]
            scores = torch.squeeze(self.forward(head, rel, item_list), dim=-1)
            order = np.argsort(scores.cpu().detach().numpy(), axis=-1)[::-1]
            picked = []
            for index in order:
                if len(picked) >= k:
                    break
                if user not in positive_by_user or item_list[index] not in positive_by_user[user]:
                    picked.append(item_list[index])
            if len(picked) < k:
                for item in self.graph.fallback_items(positive_by_user.get(user, set()), k):
                    if item not in picked:
                        picked.append(item)
                        if len(picked) >= k:
                            break
            result.append(picked)
        return result

    def fit_embeddings(self, epoch_count: int, output_log=False):
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        for epoch in _progress(range(epoch_count)):
            losses = []
            for positive, negative in self.graph.training_batches():
                loss = self.batch_loss(positive, negative)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                losses.append(loss.cpu().detach().numpy())
            if output_log:
                print("The loss after the", epoch, "epochs is", np.mean(losses))


class KGRS:
    # Public assignment interface: initialization builds the graph and model,
    # training fits embeddings, evaluation delegates to the ranker.
    def __init__(self, train_pos: np.array, train_neg: np.array, kg_lines: List[str]):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        os.chdir(base_dir)
        self.spec = _TrainSpec()
        self.batch_size = self.spec.batch_size
        self.eval_batch_size = self.spec.eval_batch_size
        self.neg_rate = self.spec.negative_rate
        self.emb_dim = self.spec.embedding_dim
        self.l1 = self.spec.use_l1
        self.margin = self.spec.margin
        self.learning_rate = self.spec.learning_rate
        self.weight_decay = self.spec.weight_decay
        self.epoch_num = self.spec.epochs
        self.device_index = self.spec.device_index
        self.kg = kg_lines
        self.dataloader = _InteractionGraph(train_pos, train_neg, self.kg, self.spec, base_dir)
        self.model = _TranslationRanker(self.dataloader, self.spec)

    def training(self):
        self.model.fit_embeddings(epoch_count=self.epoch_num)

    def eval_ctr(self, test_data: np.array) -> np.array:
        if len(test_data) == 0:
            return np.array([], dtype=np.float32)
        batches = np.array_split(test_data, max(1, len(test_data) // self.eval_batch_size))
        return self.model.score_ctr_batches(batches)

    def eval_topk(self, users: List[int], k: int = 5) -> List[List[int]]:
        return self.model.rank_users(users, k=k)
