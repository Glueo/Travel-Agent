"""Shared helpers for tests that need a tiny fake dataset."""

from travel_agent.config import Config

HEADER = ("uid,tag,start_city,target_city,days,people_number,limit_rooms,limits_room_type,"
          "hard_logic_py,nature_language,nature_language_en\n")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f'{uid},easy,{start},{target},{days},2,False,False,"[\'result=True\']",去{target}玩,go\n'
             for uid, start, target, days in rows]
    path.write_text(HEADER + "".join(lines), encoding="utf-8")


def fake_config(tmp_path):
    write_csv(tmp_path / "data/raw/easy.csv", [("a1", "上海", "杭州", 1), ("a2", "上海", "南京", 2),
                                               ("a3", "北京", "苏州", 2), ("a4", "上海", "苏州", 4)])
    write_csv(tmp_path / "data/raw/human.csv", [("h1", "上海", "苏州", 3)])
    return Config(tmp_path, tmp_path / "data", tmp_path / "runs", 5.0, "easy", "a1")
