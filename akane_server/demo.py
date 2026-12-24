"""Try the production list allocator without loading a model or a catalog."""

from .numpy_engine import exact_constrained_dp


def example(min_novel: int) -> list[int]:
    """Six hypothetical candidates, sorted by decreasing score within each group."""
    direct = [(0.32, 1), (0.17, 3)]
    familiar = [(0.21, 2)]
    novel = [(0.14, 4), (0.10, 5), (0.06, 6)]
    return exact_constrained_dp(direct, familiar, novel, k=4, min_novel=min_novel)


if __name__ == "__main__":
    for floor in range(1, 4):
        print(f"min_novel={floor}  {example(floor)}")
