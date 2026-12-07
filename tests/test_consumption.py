import json
from types import SimpleNamespace

import numpy as np
import pytest

from shifted_attention.consumption import QUALITY, counts_by_cell
from shifted_attention.data import DTYPE


class FixtureCorpus(SimpleNamespace):
    def __len__(self):
        return len(self.table)


def test_repeat_visits_witnessed_events_and_known_slots(tmp_path):
    receipts = tmp_path/"receipts"
    receipts.mkdir()
    names = ["a"*32, "b"*32]
    table = np.zeros(2,dtype=DTYPE)
    table["id"] = names
    path = "shards/n004-0000000.tar"
    corpus = FixtureCorpus(split=tmp_path,table=table,meta={"shards":[path]})
    common = dict(N=4,K=2,mode="mixed",raw=[0,1],known=[0],
                  quality={name:False for name in QUALITY},focal=["process","L01",0])
    rows = [{**common,"id":names[0],"events":[["process","L01",False,0],["process","L01",True,1],
                                               ["observation","L01",False,0]],"focal_witness":False},
            {**common,"id":names[1],"known":[1],"events":[["process","L01",True,0],
                                                           ["observation","L01",True,1]],"focal_witness":True}]
    receipt = receipts/"n004-0000000.json"
    receipt.write_text(json.dumps(dict(rows=rows,public=path)))
    keys = [[4,2,"mixed",layer,"L01",1] for layer in ("process","observation")]
    released = dict(cells=[[4,2,"mixed",2]],event_counts=keys,focal_counts=keys[:1])
    report = counts_by_cell(corpus, [1,0,0], released)
    by_layer = {r["layer"]:r for r in report["templates"]}
    assert report["root_exposure"][4] == dict(raw=[3,3,0,0],known=[2,1,0,0])
    assert {k:by_layer["process"][k] for k in ("events","events_witnessed","windows","windows_witnessed","designated","designated_witnessed")} == dict(
        events=5,events_witnessed=3,windows=3,windows_witnessed=3,designated=3,designated_witnessed=1)
    assert by_layer["observation"]["windows_witnessed"] == 1
    assert report["cells"][0]["quality"]["no_visible_root"] == dict(count=0,denominator=3,fraction=0.)
    table["recipe"] = 2
    table["w"], table["t"], table["duration_bin"] = 8192, 1000, 5
    for row, pos in zip(rows, (950,1000)):
        row["primary_duration_bin"] = 5
        row["recipe_audit"] = dict(recipe="sustained", w=8192, t=1000, positive=pos,
                                   known=pos-10, known_labels=990, eroded=pos-266,
                                   single_point=False, witnessed_first=True, role="high")
    receipt.write_text(json.dumps(dict(rows=rows,public=path)))
    geom_report = counts_by_cell(corpus,[1,0,0],released)
    geom = geom_report["replacement_geometry"][0]
    assert (geom["windows"], geom["t"], geom["known_labels"], geom["positive"], geom["known"]) == (3,3000,2970,2900,2870)
    assert (geom["high_mixed"], geom["known_high_mixed"], geom["all_positive"]) == (2,2,1)
    assert geom_report["sustained_roles"] == [dict(N=4,role="high",fault=True,windows=3)]
    table["recipe"] = 0
    rows[0].pop("quality")
    rows[1].pop("quality")
    for row in rows:
        row["events"] = [e[:3] for e in row["events"]]
    receipt.write_text(json.dumps(dict(rows=rows,public=path)))
    legacy = counts_by_cell(corpus,[0],{**released,"events_with_witnessed_root":[]})
    assert legacy["template_witness_definition"] == "target_root_witness_in_window"
    assert legacy["cells"][0]["quality"]["no_visible_root"] == dict(count=None,denominator=0,fraction=None)
    with pytest.raises(ValueError,match="missing declared visibility"):
        counts_by_cell(corpus,[0],{**released,"quality_flags":[]})
    rows.reverse()
    receipt.write_text(json.dumps(dict(rows=rows,public=path)))
    with pytest.raises(ValueError,match="receipt ID"):
        counts_by_cell(corpus,[0],released)
