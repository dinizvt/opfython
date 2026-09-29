# Copyright (c) 2020-2026 Gustavo de Rosa.
# Licensed under the Apache License, Version 2.0.

"""Share the forest operations used by the public model implementations."""

import math

import numpy as np
from numba import njit, prange

import opfython.math.distance as distance_module
import opfython.utils.constants as c

import opfython.utils.exception as e
from opfython.core.heap import Heap
from opfython.core.opf import OPF

from opfython.subgraphs.knn import KNNSubgraph


@njit(cache=True, inline="always")
def _log_squared_euclidean_pair(features_a, features_b):
    """Return the log-squared Euclidean distance of two feature vectors.

    The registered `log_squared_euclidean_distance` builds the squared
    differences in a temporary array and reduces it in a second pass, so every
    pair costs two allocations and an extra round trip through memory. This
    fused loop performs the very same operations in the same order --
    `diff = x[k] - y[k]`, `total += diff * diff` accumulated sequentially,
    then `MAX_ARC_WEIGHT * log(total + 1)` -- so the result is bit-identical
    while the temporaries disappear.
    """

    total = 0.0
    for k in range(features_a.shape[0]):
        diff = features_a[k] - features_b[k]
        total += diff * diff

    return 100000.0 * math.log(total + 1.0)


@njit(cache=True, parallel=True, nogil=True)
def _predict_supervised_core(
    train_features, costs, predicted_labels, pre_computed, pre_distances, train_idx, query_idx, query_features
):
    """Predict every query in parallel over the complete-graph forest.

    Replicates the sequential prediction loop one operation at a time so the
    resulting floats and labels are identical, bit for bit.
    """

    m = query_features.shape[0]
    n = train_features.shape[0]

    conquerors = np.empty(m, dtype=np.int64)
    out_labels = np.empty(m, dtype=np.int64)

    for i in prange(m):
        j = 0

        k = 0
        conqueror = 0

        if pre_computed:
            weight = pre_distances[train_idx[0], query_idx[i]]
        else:
            weight = _log_squared_euclidean_pair(train_features[0], query_features[i])

        min_cost = max(costs[0], weight)

        current_label = predicted_labels[0]

        while j < n - 1 and min_cost > costs[j + 1]:
            l = j + 1

            if pre_computed:
                weight = pre_distances[train_idx[l], query_idx[i]]
            else:
                weight = _log_squared_euclidean_pair(train_features[l], query_features[i])

            temp_min_cost = max(costs[j + 1], weight)
            if temp_min_cost < min_cost:
                min_cost = temp_min_cost
                conqueror = l
                current_label = predicted_labels[l]

            j += 1

        conquerors[i] = conqueror
        out_labels[i] = current_label

    return conquerors, out_labels


@njit(cache=True, inline="always")
def _new_active_list(n):
    """Return the unsettled nodes in ascending order, plus their slots.

    `active` lists the nodes that are not settled yet and `slot[q]` is the
    position of `q` inside it, which makes the removal of a settled node a
    single shifting pass instead of the two full scans of the node set that
    rebuilding the list from the colours would cost at every step.
    """

    active = np.arange(n, dtype=np.int64)
    slot = np.arange(n, dtype=np.int64)

    return active, slot


@njit(cache=True, inline="always")
def _settle_active(active, slot, count, node):
    """Drop a settled node from the active list, keeping it sorted ascending.

    The relaxation order of the original full-row loop is the ascending node
    order, and the shifting pass preserves it, so the heap sees exactly the
    same sequence of updates.
    """

    position = slot[node]
    for j in range(position, count - 1):
        following = active[j + 1]
        active[j] = following
        slot[following] = j

    return count - 1


@njit(cache=True, parallel=True, nogil=True)
def _weight_row_active(features, node, active, count, cost_p, heap_cost, row, flags):
    """Compute the weight row of `node` and which entries improve their cost.

    Settled nodes (color == 2) can never be improved again: their final cost
    is <= any future cost_p, so max(cost_p, weight) < heap_cost[q] is
    impossible. Skipping them halves the total distance work (sum n-k over
    steps) while producing bit-identical results. The active list preserves
    the ascending node order of the original full-row relaxation.

    The improvement test is evaluated here, in the same parallel region as the
    distances, because it reads `heap_cost` at scattered positions: the
    feature rows streamed by the eight threads evict it from the cache between
    steps, and a serial pass over the whole active set then pays a cache miss
    per node. Only the entries that pass are visited by the sequential
    relaxation, which reads nothing but the contiguous flags.
    """

    fi = features[node]

    for j in prange(count):
        q = active[j]
        weight = _log_squared_euclidean_pair(fi, features[q])
        row[j] = weight
        current = heap_cost[q]
        flags[j] = cost_p < current and max(cost_p, weight) < current


@njit(cache=True, nogil=True)
def _minimax_core(features, is_prototype, labels, predicted_labels, preds, update_labels):
    """Run the minimax forest Dijkstra over array state only.

    Replicates the Python Heap and relaxation loop operation by operation so
    the visitation order, costs, predecessors, and labels are bit-identical.
    The weight row of each removed node is computed on the fly, keeping
    memory at O(n) instead of O(n²).
    """

    n = features.shape[0]

    heap_cost = np.empty(n, dtype=np.float64)
    color = np.zeros(n, dtype=np.int64)
    heap_p = np.full(n, -1, dtype=np.int64)
    pos = np.full(n, -1, dtype=np.int64)
    last = -1

    pred = preds.copy()
    predicted_label = predicted_labels.copy()
    out_labels = labels.copy()
    out_costs = np.empty(n, dtype=np.float64)
    idx_nodes = np.empty(n, dtype=np.int64)
    active, slot = _new_active_list(n)
    count = n
    row = np.empty(n, dtype=np.float64)
    flags = np.empty(n, dtype=np.bool_)
    k = 0

    for i in range(n):
        if is_prototype[i]:
            pred[i] = -1
            predicted_label[i] = labels[i]
            heap_cost[i] = 0.0
            # insert(i)
            last += 1
            heap_p[last] = i
            color[i] = 1
            pos[i] = last
            # go_up(last)
            j = last
            while j > 0:
                dad = (j - 1) // 2
                if heap_cost[heap_p[j]] < heap_cost[heap_p[dad]]:
                    heap_p[j], heap_p[dad] = heap_p[dad], heap_p[j]
                    pos[heap_p[j]] = j
                    pos[heap_p[dad]] = dad
                    j = dad
                else:
                    break
        else:
            heap_cost[i] = 1.7976931348623157e308

    while last != -1:
        # remove()
        node = heap_p[0]
        color[node] = 2
        heap_p[0] = heap_p[last]
        pos[heap_p[0]] = 0
        pos[node] = -1
        heap_p[last] = -1
        last -= 1
        # go_down(0)
        i = 0
        while True:
            left = 2 * i + 1
            right = 2 * i + 2
            target = i
            if left <= last and heap_cost[heap_p[left]] < heap_cost[heap_p[target]]:
                target = left
            if right <= last and heap_cost[heap_p[right]] < heap_cost[heap_p[target]]:
                target = right
            if target != i:
                heap_p[i], heap_p[target] = heap_p[target], heap_p[i]
                pos[heap_p[i]] = i
                pos[heap_p[target]] = target
                i = target
            else:
                break

        idx_nodes[k] = node
        k += 1
        out_costs[node] = heap_cost[node]

        cost_p = heap_cost[node]
        count = _settle_active(active, slot, count, node)
        _weight_row_active(features, node, active, count, cost_p, heap_cost, row, flags)
        for j in range(count):
            if flags[j]:
                q = active[j]
                weight = row[j]

                current_cost = max(cost_p, weight)
                pred[q] = node
                predicted_label[q] = predicted_label[node]
                if update_labels:
                    out_labels[q] = predicted_label[q]

                # update(q, current_cost)
                heap_cost[q] = current_cost
                if color[q] == 0:
                    last += 1
                    heap_p[last] = q
                    color[q] = 1
                    pos[q] = last
                    j2 = last
                    while j2 > 0:
                        dad = (j2 - 1) // 2
                        if heap_cost[heap_p[j2]] < heap_cost[heap_p[dad]]:
                            heap_p[j2], heap_p[dad] = heap_p[dad], heap_p[j2]
                            pos[heap_p[j2]] = j2
                            pos[heap_p[dad]] = dad
                            j2 = dad
                        else:
                            break
                else:
                    j2 = pos[q]
                    while j2 > 0:
                        dad = (j2 - 1) // 2
                        if heap_cost[heap_p[j2]] < heap_cost[heap_p[dad]]:
                            heap_p[j2], heap_p[dad] = heap_p[dad], heap_p[j2]
                            pos[heap_p[j2]] = j2
                            pos[heap_p[dad]] = dad
                            j2 = dad
                        else:
                            break

    return idx_nodes[:k], out_costs, pred, predicted_label, out_labels


@njit(cache=True, parallel=True, nogil=True)
def _mst_core(features, labels, pred, costs, status):
    """Run the prototype minimum spanning tree over array state only.

    Replicates the Python Heap and the relaxation loop of
    `SupervisedOPF._find_prototypes` operation by operation, so the removal
    order, the costs, the predecessors and the prototypes are bit-identical.
    The weight row of each removed node is computed on the fly and the
    relaxation stays inside the compiled loop, so no per-node Python work
    remains.
    """

    n = features.shape[0]

    heap_cost = np.empty(n, dtype=np.float64)
    color = np.zeros(n, dtype=np.int64)
    heap_p = np.full(n, -1, dtype=np.int64)
    pos = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        heap_cost[i] = 1.7976931348623157e308

    # insert(0): the first node enters the queue alone, with `FLOAT_MAX` cost.
    last = 0
    heap_p[0] = 0
    color[0] = 1
    pos[0] = 0

    prototypes = np.empty(n, dtype=np.int64)
    n_prototypes = 0
    active, slot = _new_active_list(n)
    count = n
    row = np.empty(n, dtype=np.float64)
    flags = np.empty(n, dtype=np.bool_)

    while last != -1:
        # remove()
        node = heap_p[0]
        color[node] = 2
        heap_p[0] = heap_p[last]
        pos[heap_p[0]] = 0
        pos[node] = -1
        heap_p[last] = -1
        last -= 1
        # go_down(0)
        i = 0
        while True:
            left = 2 * i + 1
            right = 2 * i + 2
            target = i
            if left <= last and heap_cost[heap_p[left]] < heap_cost[heap_p[target]]:
                target = left
            if right <= last and heap_cost[heap_p[right]] < heap_cost[heap_p[target]]:
                target = right
            if target != i:
                heap_p[i], heap_p[target] = heap_p[target], heap_p[i]
                pos[heap_p[i]] = i
                pos[heap_p[target]] = target
                i = target
            else:
                break

        costs[node] = heap_cost[node]

        pred_node = pred[node]
        if pred_node != -1 and labels[node] != labels[pred_node]:
            if status[node] != 1:
                status[node] = 1
                prototypes[n_prototypes] = node
                n_prototypes += 1

            if status[pred_node] != 1:
                status[pred_node] = 1
                prototypes[n_prototypes] = pred_node
                n_prototypes += 1

        count = _settle_active(active, slot, count, node)
        # The prototype search compares raw weights, so `cost_p` is -inf.
        _weight_row_active(features, node, active, count, -np.inf, heap_cost, row, flags)
        for j in range(count):
            if flags[j]:
                q = active[j]

                pred[q] = node

                # update(q, weight)
                heap_cost[q] = row[j]
                if color[q] == 0:
                    last += 1
                    heap_p[last] = q
                    color[q] = 1
                    pos[q] = last
                    j2 = last
                    while j2 > 0:
                        dad = (j2 - 1) // 2
                        if heap_cost[heap_p[j2]] < heap_cost[heap_p[dad]]:
                            heap_p[j2], heap_p[dad] = heap_p[dad], heap_p[j2]
                            pos[heap_p[j2]] = j2
                            pos[heap_p[dad]] = dad
                            j2 = dad
                        else:
                            break
                else:
                    j2 = pos[q]
                    while j2 > 0:
                        dad = (j2 - 1) // 2
                        if heap_cost[heap_p[j2]] < heap_cost[heap_p[dad]]:
                            heap_p[j2], heap_p[dad] = heap_p[dad], heap_p[j2]
                            pos[heap_p[j2]] = j2
                            pos[heap_p[dad]] = dad
                            j2 = dad
                        else:
                            break

    return prototypes[:n_prototypes]


def _predict_knn(model: OPF, features: np.ndarray, indexes: np.ndarray | None) -> KNNSubgraph:
    subgraph = model.subgraph
    if not isinstance(subgraph, KNNSubgraph):
        raise e.BuildError("`subgraph` should be a KNNSubgraph before prediction.")

    predictions = KNNSubgraph(features, I=indexes)
    model._validate_pre_distances(predictions, subgraph)
    best_k = subgraph.best_k

    distances = np.zeros(best_k + 1)
    neighbours_idx = np.zeros(best_k + 1)

    for node in predictions.nodes:
        cost = -c.FLOAT_MAX
        distances.fill(c.FLOAT_MAX)

        for j, neighbour in enumerate(subgraph.nodes):
            if model.pre_computed_distance:
                distances[best_k] = model.pre_distances[node.idx][neighbour.idx]
            else:
                distances[best_k] = model.distance_fn(node.features, neighbour.features)

            neighbours_idx[best_k] = j
            cur_k = best_k

            # Strict comparisons preserve training-node order for equal distances
            while cur_k > 0 and distances[cur_k] < distances[cur_k - 1]:
                distances[cur_k], distances[cur_k - 1] = distances[cur_k - 1], distances[cur_k]
                neighbours_idx[cur_k], neighbours_idx[cur_k - 1] = neighbours_idx[cur_k - 1], neighbours_idx[cur_k]
                cur_k -= 1

        density = 0.0
        for k in range(best_k):
            density += np.exp(-distances[k] / subgraph.constant)
        density /= best_k
        density = (
            (c.MAX_DENSITY - 1)
            * (density - subgraph.min_density)
            / (subgraph.max_density - subgraph.min_density + c.EPSILON)
        ) + 1

        for k in range(best_k):
            if distances[k] != c.FLOAT_MAX:
                neighbour = subgraph.nodes[int(neighbours_idx[k])]
                current_cost = np.minimum(neighbour.cost, density)
                if current_cost > cost:
                    cost = current_cost
                    node.predicted_label = neighbour.predicted_label
                    node.cluster_label = neighbour.cluster_label

    return predictions


def _grow_minimax_forest(model: OPF, update_labels: bool = False) -> None:
    subgraph = model.subgraph
    if subgraph is None:
        raise e.BuildError("`subgraph` is None.")

    heap = Heap(size=subgraph.n_nodes)

    for i, node in enumerate(subgraph.nodes):
        if node.status == c.PROTOTYPE:
            node.pred = c.NIL
            node.predicted_label = node.label
            heap.cost[i] = 0
            heap.insert(i)
        else:
            heap.cost[i] = c.FLOAT_MAX

    nodes = subgraph.nodes
    heap_cost = heap.cost
    heap_update = heap.update
    distance_fn = model.distance_fn
    pre_distances = model.pre_distances
    pre_computed = model.pre_computed_distance

    # Compiled parallel path: weights for every active node are computed in
    # one batch without the GIL; the heap operations keep their exact order.
    fast_path = (
        not pre_computed
        and distance_fn is distance_module.DISTANCES["log_squared_euclidean"]
        and subgraph.n_nodes > 1
        and nodes[0].features.dtype == np.float64
    )

    if fast_path:
        features = np.asarray([n.features for n in nodes], dtype=np.float64)
        labels = np.asarray([n.label for n in nodes], dtype=np.int64)
        predicted_labels = np.asarray([n.predicted_label for n in nodes], dtype=np.int64)
        is_prototype = np.asarray([n.status == c.PROTOTYPE for n in nodes], dtype=np.bool_)
        preds = np.asarray([n.pred for n in nodes], dtype=np.int64)

        idx_arr, out_costs, out_pred, out_predicted, out_label = _minimax_core(
            features, is_prototype, labels, predicted_labels, preds, update_labels
        )

        subgraph.idx_nodes = idx_arr.tolist()
        for i in range(subgraph.n_nodes):
            node = nodes[i]
            node.cost = float(out_costs[i])
            node.pred = int(out_pred[i])
            node.predicted_label = int(out_predicted[i])
            if update_labels:
                node.label = int(out_label[i])
    else:
        while not heap.is_empty():
            p = heap.remove()
            node = nodes[p]
            subgraph.idx_nodes.append(p)
            node.cost = heap_cost[p]

            cost_p = heap_cost[p]
            for q, neighbour in enumerate(nodes):
                if p != q and cost_p < heap_cost[q]:
                    if pre_computed:
                        weight = pre_distances[node.idx][neighbour.idx]
                    else:
                        weight = distance_fn(node.features, neighbour.features)

                    current_cost = max(cost_p, weight)
                    if current_cost < heap_cost[q]:
                        neighbour.pred = p
                        neighbour.predicted_label = node.predicted_label
                        if update_labels:
                            neighbour.label = neighbour.predicted_label

                        heap_update(q, current_cost)
