from main import build_database, process_all_files
from tests.helpers import FakeEmbedder


def test_build_database_rebuilds_only_when_needed(tmp_path):
    texts_dir = tmp_path / "texts"
    texts_dir.mkdir()
    db_path = tmp_path / "db" / "search.sqlite3"
    doc = texts_dir / "doc.txt"
    doc.write_text("Термическая обработка стали включает нагрев и охлаждение.", encoding="utf-8")

    embedder = FakeEmbedder()
    storage, returned_embedder, count = build_database(
        str(texts_dir), str(db_path), embedding_gen=embedder
    )
    assert returned_embedder is embedder
    assert count > 0
    assert count == storage.count_chunks()
    assert len(embedder.batch_calls) == 1

    # Unchanged files: no extraction, no embedding calls.
    second_embedder = FakeEmbedder()
    storage2, _, count2 = build_database(
        str(texts_dir), str(db_path), embedding_gen=second_embedder
    )
    assert count2 == count
    assert second_embedder.batch_calls == []

    # Modified file triggers a rebuild.
    doc.write_text("Доменная печь используется для выплавки чугуна.", encoding="utf-8")
    storage3, _, count3 = build_database(
        str(texts_dir), str(db_path), embedding_gen=second_embedder
    )
    assert count3 > 0
    assert len(second_embedder.batch_calls) == 1
    chunks = storage3.get_chunks(range(count3))
    assert any("Доменная печь" in chunk.text for chunk in chunks.values())
    assert all("Термическая обработка" not in chunk.text for chunk in chunks.values())

    # Removing all files produces an initialized but empty database.
    doc.unlink()
    storage4, _, count4 = build_database(
        str(texts_dir), str(db_path), embedding_gen=second_embedder
    )
    assert count4 == 0
    assert storage4.is_initialized()

    # An empty database with matching hashes is considered up to date.
    storage5, _, count5 = build_database(
        str(texts_dir), str(db_path), embedding_gen=second_embedder
    )
    assert count5 == 0
    assert storage5.is_initialized()
    assert len(second_embedder.batch_calls) == 1


def test_process_all_files_tracks_chunk_indices_per_file(tmp_path):
    texts_dir = tmp_path / "texts"
    texts_dir.mkdir()
    long_text = " ".join(f"Предложение номер {i} про сталь и печь." for i in range(80))
    (texts_dir / "a.txt").write_text(long_text, encoding="utf-8")
    (texts_dir / "b.txt").write_text("Короткий текст про никель.", encoding="utf-8")

    texts, paths, chunk_indices, hashes = process_all_files(str(texts_dir))

    assert texts
    assert set(hashes) == {str(texts_dir / "a.txt"), str(texts_dir / "b.txt")}
    assert paths.count(str(texts_dir / "b.txt")) == 1
    b_index = paths.index(str(texts_dir / "b.txt"))
    assert chunk_indices[b_index] == 0
    assert chunk_indices[:b_index] == list(range(b_index))
