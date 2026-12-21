def ordered_pair(gene_a: str, gene_b: str) -> tuple[str, str]:
    gene_a = gene_a.strip()
    gene_b = gene_b.strip()
    try:
        gene_a_number = int(gene_a)
        gene_b_number = int(gene_b)
    except ValueError as error:
        raise ValueError("Entrez gene IDs must be integers") from error
    return (gene_a, gene_b) if gene_a_number <= gene_b_number else (gene_b, gene_a)
