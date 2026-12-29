from copy import deepcopy
from pathlib import Path
import json
import sys
import tempfile
import threading
import unittest
import urllib.request
import urllib.error
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from localnav.grid_labeling import LabelStore,LabelConflict
from tools.grid.serve_grid_review import create_server


def fixture(root):
    project=root/"experiments/grid_20261105";project.mkdir(parents=True)
    frames=root/"output/grid_20261105/frames";frames.mkdir(parents=True)
    refs=project/"references";refs.mkdir()
    template=dict(role="retrieval_labels",frames_manifest_sha256="fixture",
        points=[dict(id="p00",xyz_m=[0,0,0]),dict(id="p44",xyz_m=[4,4,0])],
        rows=[dict(sample_id=i,image=f"frame_{i}.jpg",timestamp_s=90.+5*i,
            eligible=False,negative=False,positive_reference_ids=[],gcps=[]) for i in range(3)])
    (project/"labels.template.json").write_text(json.dumps(template))
    (project/"project.json").write_text(json.dumps(dict(work_dir="../../output/grid_20261105")))
    (project/"references.json").write_text(json.dumps(dict(images=[dict(id=id,image=f"references/{id}.jfif",coarse_point_id=id) for id in ("p00","p44")])))
    for r in template["rows"]:(frames/r["image"]).write_bytes(bytes(range(100)))
    for id in ("p00","p44"):(refs/f"{id}.jfif").write_bytes(b"reference")
    return project,template


class LabelPersistence(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.project,self.template=fixture(self.root);self.store=LabelStore(self.root)

    def tearDown(self):self.temp.cleanup()

    def test_assets_load_without_a_gallery_cache_or_manual_paths(self):
        state=self.store.load()
        self.assertEqual(state["data"]["_ui"]["cursor_index"],1)
        self.assertTrue(state["inventory"]["ready"])
        self.assertEqual(state["inventory"]["frame_count"],3)
        self.assertIn("/references/p00.jfif",state["references"][0]["url"])

    def test_save_resume_and_backup_preserve_labels_and_cursor(self):
        state=self.store.load();data=state["data"]
        data["rows"][1].update(eligible=True,positive_reference_ids=["p44"])
        data["_ui"]["cursor_index"]=2
        first=self.store.save(data,state["revision"])
        resumed=self.store.load()
        self.assertTrue(resumed["resumed"])
        self.assertEqual(resumed["data"]["rows"][1]["positive_reference_ids"],["p44"])
        self.assertEqual(resumed["data"]["_ui"]["cursor_index"],2)
        data["rows"][2].update(eligible=True,negative=True)
        self.store.save(data,first["revision"])
        backups=list((self.project/"labels_history").glob("*.json"))
        self.assertEqual(len(backups),1)
        previous=json.loads(backups[0].read_text())
        self.assertFalse(previous["rows"][2]["eligible"])

    def test_another_tab_cannot_silently_overwrite_newer_work(self):
        a=self.store.load();b=self.store.load()
        a["data"]["rows"][0].update(eligible=True,negative=True)
        self.store.save(a["data"],a["revision"])
        with self.assertRaises(LabelConflict):self.store.save(b["data"],b["revision"])
        self.assertTrue(self.store.load()["data"]["rows"][0]["negative"])

    def test_invalid_imports_do_not_create_or_replace_a_label_file(self):
        for change in (lambda d:d.update(frames_manifest_sha256="other"),
            lambda d:d["rows"][0].update(image="wrong.jpg"),
            lambda d:d["rows"][0].update(negative=True,positive_reference_ids=["p44"]),
            lambda d:d["rows"][0].update(eligible=True)):
            value=deepcopy(self.template);change(value)
            with self.assertRaises(ValueError):self.store.save(value,"new")
        self.assertFalse(self.store.saved_path.exists())

    def test_missing_assets_are_identified(self):
        (self.root/"output/grid_20261105/frames/frame_1.jpg").unlink()
        inventory=self.store.inventory()
        self.assertFalse(inventory["ready"])
        self.assertEqual(inventory["missing_frames"],["frame_1.jpg"])

    def test_approximate_xy_annotations_save_without_changing_reference_labels(self):
        state=self.store.load();r=state['data']['rows'][1]
        r.update(eligible=True,positive_reference_ids=['p44'])
        r['ground_hints']=[dict(landmark_id='xy_6_6',u=10,v=20,x_m=6,y_m=6,z_m=0,
            uncertainty_m=1,source='manual_visual_estimate',role='development_hint',metric_truth_eligible=False)]
        self.store.save(state['data'],state['revision']);resumed=self.store.load()['data']['rows'][1]
        self.assertEqual(resumed['positive_reference_ids'],['p44'])
        self.assertEqual(resumed['ground_hints'][0]['x_m'],6)
        r['ground_hints'][0]['metric_truth_eligible']=True
        with self.assertRaises(ValueError):self.store.validate(state['data'])

    def test_pass_ranges_must_have_valid_nonoverlapping_recording_endpoints(self):
        d=self.store.load()['data'];p=dict(id='pass_01',start_index=0,end_index=1,
            start_sample_id=0,end_sample_id=1,start_time_s=90,end_time_s=95,
            purpose='development',independent_session=False)
        d['mission_passes']=[p];self.store.validate(d)
        d['mission_passes'].append(dict(p,id='pass_02'))
        with self.assertRaises(ValueError):self.store.validate(d)
        d['mission_passes']=[dict(p,independent_session=True)]
        with self.assertRaises(ValueError):self.store.validate(d)

    def test_server_save_resume_ranges_and_origin_checks(self):
        server=create_server(self.root,0);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f"http://127.0.0.1:{server.server_port}"
        try:
            with urllib.request.urlopen(base+"/api/grid-labeler/state") as response:state=json.load(response)
            state["data"]["rows"][1].update(eligible=True,positive_reference_ids=["p44"])
            payload=json.dumps(dict(data=state["data"],revision=state["revision"])).encode()
            request=urllib.request.Request(base+"/api/grid-labeler/labels",data=payload,
                headers={"Content-Type":"application/json","Origin":base})
            with urllib.request.urlopen(request) as response:self.assertTrue(json.load(response)["ok"])
            with urllib.request.urlopen(base+"/api/grid-labeler/state") as response:
                self.assertEqual(json.load(response)["data"]["rows"][1]["positive_reference_ids"],["p44"])
            for span,length in [("bytes=10-19",10),("bytes=-8",8)]:
                with urllib.request.urlopen(urllib.request.Request(base+"/output/grid_20261105/frames/frame_0.jpg",headers={"Range":span})) as response:
                    self.assertEqual(response.status,206);self.assertEqual(len(response.read()),length)
            blocked=urllib.request.Request(base+"/api/grid-labeler/labels",data=payload,
                headers={"Content-Type":"application/json","Origin":"http://another-site.invalid"})
            with self.assertRaises(urllib.error.HTTPError) as caught:urllib.request.urlopen(blocked)
            self.assertEqual(caught.exception.code,403)
        finally:server.shutdown();server.server_close();thread.join()


if __name__=="__main__":unittest.main()
