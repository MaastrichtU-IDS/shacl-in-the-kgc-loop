from loaders.loader import Loader, DataEntry


def get_loader():
    bench_dir = "custom_family_bench"
    entry = DataEntry(
        entry_id="335_335",
        text_filepaths=[f"{bench_dir}/royalty/denoised_texts_fuzzy_match/Q57304.txt"],
        ontology_filepath=f"{bench_dir}/family_published_TBOX.ttl",
        shacl_filepath=f"{bench_dir}/family_shacl_trimmed.ttl",
        data_graph_path=None,   # start from an empty graph (extract from scratch)
    )
    return Loader([entry])
