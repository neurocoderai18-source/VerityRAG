"""Pin two releases of the scikit-learn API documentation (BSD-3-Clause)."""

from fetch import ROOT, fetch

versions = ("0.20.4", "1.5.2")
modules = [
    "ensemble/forest",
    "ensemble/gradient_boosting",
    "linear_model/logistic",
    "cluster/k_means_",
    "svm/classes",
    "decomposition/pca",
    "manifold/t_sne",
    "neural_network/multilayer_perceptron",
    "tree/tree",
    "linear_model/coordinate_descent",
    "linear_model/ridge",
    "neighbors/classification",
    "preprocessing/data",
]
modern = [
    "ensemble/_forest",
    "ensemble/_gb",
    "linear_model/_logistic",
    "cluster/_kmeans",
    "svm/_classes",
    "decomposition/_pca",
    "manifold/_t_sne",
    "neural_network/_multilayer_perceptron",
    "tree/_classes",
    "linear_model/_coordinate_descent",
    "linear_model/_ridge",
    "neighbors/_classification",
    "preprocessing/_data",
]


def url(v, i):
    module = (modules if v == versions[0] else modern)[i]
    return f"https://raw.githubusercontent.com/scikit-learn/scikit-learn/{v}/sklearn/{module}.py"


def download(i):
    for v in versions:
        fetch(url(v, i), ROOT / f"{v}-{i}.py")


if __name__ == "__main__":
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(download, range(len(modules))))
    for v in versions:
        fetch(
            f"https://raw.githubusercontent.com/scikit-learn/scikit-learn/{v}/COPYING",
            ROOT / f"LICENSE-{v}",
        )
