import zipfile

from application.commands.prepare_data import pack


def test_only_train_and_val_are_packed_with_the_paths_of_the_official_zips(tmp_path):
    for split in ("train", "val", "test"):
        folder = tmp_path / "somewhere" / "gtFine" / split / "city"
        folder.mkdir(parents=True)
        (folder / "a_gtFine_labelIds.png").write_bytes(b"x")
        (folder / "a_gtFine_color.png").write_bytes(b"x")
    assert pack(tmp_path / "somewhere" / "gtFine", "*_gtFine_labelIds.png", tmp_path / "out.zip") == 2
    with zipfile.ZipFile(tmp_path / "out.zip") as archive:
        assert archive.namelist() == [f"gtFine/{s}/city/a_gtFine_labelIds.png" for s in ("train", "val")]
