import numpy as np
from collections import Counter
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector):
    """
    Под критерием Джини здесь подразумевается следующая функция:
    $$Q(R) = H(R) -\frac {|R_l|}{|R|}H(R_l) -\frac {|R_r|}{|R|}H(R_r)$$,
    $R$ — множество объектов, $R_l$ и $R_r$ — объекты, попавшие в левое и правое поддерево,
     $H(R) = 1-p_1^2-p_0^2$, $p_1$, $p_0$ — доля объектов класса 1 и 0 соответственно.

    Указания:
    * Пороги, приводящие к попаданию в одно из поддеревьев пустого множества объектов, не рассматриваются.
    * В качестве порогов, нужно брать среднее двух сосдених (при сортировке) значений признака
    * Поведение функции в случае константного признака может быть любым.
    * При одинаковых приростах Джини нужно выбирать минимальный сплит.
    * За наличие в функции циклов балл будет снижен. Векторизуйте! :)

    :param feature_vector: вещественнозначный вектор значений признака
    :param target_vector: вектор классов объектов,  len(feature_vector) == len(target_vector)

    :return thresholds: отсортированный по возрастанию вектор со всеми возможными порогами, по которым объекты можно
     разделить на две различные подвыборки, или поддерева
    :return ginis: вектор со значениями критерия Джини для каждого из порогов в thresholds len(ginis) == len(thresholds)
    :return threshold_best: оптимальный порог (число)
    :return gini_best: оптимальное значение критерия Джини (число)
    """
    # ╰( ͡° ͜ʖ ͡° )つ──☆*:・ﾟ
    feature_vector = np.asarray(feature_vector, dtype=float).reshape(-1)
    target_vector = np.asarray(target_vector).reshape(-1)
    if feature_vector.size != target_vector.size:
        raise ValueError("feature_vector and target_vector must have the same size")
    if feature_vector.size == 0:
        return np.array([]), np.array([]), None, None
    if not np.all(np.isfinite(feature_vector)):
        raise ValueError("feature_vector must contain only finite values")
    sorted_indices = np.argsort(feature_vector, kind="mergesort")
    sorted_features = feature_vector[sorted_indices]
    sorted_targets = target_vector[sorted_indices]
    split_positions = np.flatnonzero(sorted_features[:-1] < sorted_features[1:])
    if split_positions.size == 0:
        return np.array([]), np.array([]), None, None
    left_values = sorted_features[split_positions]
    right_values = sorted_features[split_positions + 1]
    thresholds = left_values / 2 + right_values / 2
    thresholds = np.where(thresholds >= right_values, left_values, thresholds)
    classes, target_codes = np.unique(sorted_targets, return_inverse=True)
    class_counts = np.eye(classes.size, dtype=float)[target_codes]
    cumulative_counts = np.cumsum(class_counts, axis=0)
    left_counts = split_positions + 1
    right_counts = feature_vector.size - left_counts
    left_class_counts = cumulative_counts[split_positions]
    right_class_counts = np.sum(class_counts, axis=0) - left_class_counts
    left_probabilities = left_class_counts / left_counts[:, np.newaxis]
    right_probabilities = right_class_counts / right_counts[:, np.newaxis]
    left_ginis = 1 - np.sum(left_probabilities ** 2, axis=1)
    right_ginis = 1 - np.sum(right_probabilities ** 2, axis=1)
    parent_probabilities = np.sum(class_counts, axis=0) / feature_vector.size
    parent_gini = 1 - np.sum(parent_probabilities ** 2)
    ginis = parent_gini - (
        left_counts / feature_vector.size * left_ginis
        + right_counts / feature_vector.size * right_ginis
    )
    best_index = np.argmax(ginis)
    threshold_best = thresholds[best_index]
    gini_best = ginis[best_index]
    return thresholds, ginis, threshold_best, gini_best


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if np.any(list(map(lambda x: x != "real" and x != "categorical", feature_types))):
            raise ValueError("There is unknown feature type")

        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        if np.all(sub_y == sub_y[0]):
            node["type"] = "terminal"
            node["class"] = sub_y[0]
            return

        if self.max_depth is not None and depth >= self.max_depth:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        if sub_y.size < self._min_samples_split_:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        if sub_y.size < 2 * self._min_samples_leaf_:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        feature_best, threshold_best, gini_best, split = None, None, None, None
        categories_best = None

        for feature in range(sub_X.shape[1]):
            feature_type = self.feature_types[feature]
            categories_map = {}
            source_vector = sub_X[:, feature]

            if feature_type == "real":
                feature_vector = np.asarray(source_vector, dtype=float)
            elif feature_type == "categorical":
                counts = Counter(source_vector)
                clicks = Counter(source_vector[sub_y == self.classes_[-1]])
                ratio = {}
                for key, current_count in counts.items():
                    current_click = clicks[key]
                    ratio[key] = current_click / current_count

                sorted_categories = sorted(
                    ratio.items(),
                    key=lambda item: item[1]
                )
                categories_map = dict(
                    zip(
                        list(map(lambda item: item[0], sorted_categories)),
                        range(len(sorted_categories))
                    )
                )
                feature_vector = np.array(
                    list(map(lambda x: categories_map[x], source_vector)),
                    dtype=float
                )
            else:
                raise ValueError("There is unknown feature type")

            thresholds, ginis, _, _ = find_best_split(feature_vector, sub_y)
            if thresholds.size == 0:
                continue

            sorted_feature_vector = np.sort(feature_vector)
            left_counts = np.searchsorted(sorted_feature_vector, thresholds, side="right")
            valid_splits = (
                (left_counts >= self._min_samples_leaf_)
                & (sub_y.size - left_counts >= self._min_samples_leaf_)
            )
            if not np.any(valid_splits):
                continue

            valid_ginis = np.where(valid_splits, ginis, -np.inf)
            best_index = np.argmax(valid_ginis)
            gini = valid_ginis[best_index]

            if gini_best is None or gini > gini_best:
                feature_best = feature
                gini_best = gini
                threshold_best = thresholds[best_index]
                split = feature_vector <= threshold_best

                if feature_type == "categorical":
                    categories_best = [
                        category for category, category_index in categories_map.items()
                        if category_index <= threshold_best
                    ]

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = Counter(sub_y).most_common(1)[0][0]
            return

        node["type"] = "nonterminal"
        node["feature_split"] = feature_best
        if self.feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        elif self.feature_types[feature_best] == "categorical":
            node["categories_split"] = categories_best
        else:
            raise ValueError("There is unknown feature type")

        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split], sub_y[split], node["left_child"], depth + 1)
        self._fit_node(
            sub_X[np.logical_not(split)],
            sub_y[np.logical_not(split)],
            node["right_child"],
            depth + 1
        )

    def _predict_node(self, x, node):
        # ╰( ͡° ͜ʖ ͡° )つ──☆*:・ﾟ
        if node["type"] == "terminal":
            return node["class"]
        feature = node["feature_split"]
        if self.feature_types[feature] == "real":
            go_left = float(x[feature]) <= node["threshold"]
        else:
            go_left = x[feature] in node["categories_split"]
        if go_left:
            return self._predict_node(x, node["left_child"])
        return self._predict_node(x, node["right_child"])

    def fit(self, X, y):
        X = np.asarray(X)
        y = np.asarray(y).reshape(-1)
        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array")
        if X.shape[0] != y.size:
            raise ValueError("X and y must contain the same number of objects")
        if X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must contain at least one object and one feature")
        if len(self.feature_types) != X.shape[1]:
            raise ValueError("feature_types must contain one type for each feature")
        if self.max_depth is not None:
            if not isinstance(self.max_depth, (int, np.integer)) or self.max_depth < 1:
                raise ValueError("max_depth must be a positive integer or None")
        if self.min_samples_split is not None:
            if isinstance(self.min_samples_split, (int, np.integer)):
                if self.min_samples_split < 2:
                    raise ValueError("min_samples_split must be at least 2")
            elif isinstance(self.min_samples_split, (float, np.floating)):
                if not 0 < self.min_samples_split <= 1:
                    raise ValueError("min_samples_split must be in (0, 1]")
            else:
                raise ValueError("min_samples_split must be an integer, a float or None")
        if self.min_samples_leaf is not None:
            if isinstance(self.min_samples_leaf, (int, np.integer)):
                if self.min_samples_leaf < 1:
                    raise ValueError("min_samples_leaf must be at least 1")
            elif isinstance(self.min_samples_leaf, (float, np.floating)):
                if not 0 < self.min_samples_leaf <= 0.5:
                    raise ValueError("min_samples_leaf must be in (0, 0.5]")
            else:
                raise ValueError("min_samples_leaf must be an integer, a float or None")
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]
        if self.min_samples_split is None:
            min_samples_split = 2
        elif isinstance(self.min_samples_split, (int, np.integer)):
            min_samples_split = int(self.min_samples_split)
        else:
            min_samples_split = int(np.ceil(self.min_samples_split * X.shape[0]))
        if self.min_samples_leaf is None:
            min_samples_leaf = 1
        elif isinstance(self.min_samples_leaf, (int, np.integer)):
            min_samples_leaf = int(self.min_samples_leaf)
        else:
            min_samples_leaf = int(np.ceil(self.min_samples_leaf * X.shape[0]))
        self._min_samples_split_ = max(min_samples_split, 2 * min_samples_leaf)
        self._min_samples_leaf_ = min_samples_leaf
        self._tree = {}
        self._fit_node(X, y, self._tree)
        return self

    def predict(self, X):
        if not hasattr(self, "classes_"):
            raise ValueError("The tree must be fitted before prediction")
        X = np.asarray(X)
        if X.ndim != 2:
            raise ValueError("X must be a two-dimensional array")
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X must contain the same number of features as the training data")
        predicted = []
        for x in X:
            predicted.append(self._predict_node(x, self._tree))
        return np.asarray(predicted, dtype=self.classes_.dtype)
