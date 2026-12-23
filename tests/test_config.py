import os

from nextcourse import config


def test_work_dir_is_a_new_folder_inside_the_named_one(tmp_path, monkeypatch):
    monkeypatch.setenv(config.WORK_ENV, str(tmp_path))
    work = config.Config().work_dir
    assert os.path.dirname(work) == str(tmp_path)
    assert os.path.isdir(work) and work != str(tmp_path)
