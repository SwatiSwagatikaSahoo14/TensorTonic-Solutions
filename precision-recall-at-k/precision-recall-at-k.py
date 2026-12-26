def precision_recall_at_k(recommended: list, relevant: list, k: int) -> list[float]:
    """
    Returns [precision, recall] as a list of two floats.
    """
    # Write code here
    top_k = recommended[:k]
    relevant_set= set(relevant)
    hits= len(set(top_k) & relevant_set)
    precision= hits/ k if k>0 else 0.0
    recall= hits/ len(relevant_set) if relevant_set else 0.0

    return [precision, recall]
    