"""Expose one verified CMHT ZIP shard to the frozen DSERT evaluation loader."""
import hashlib
import json
import pickle
import tempfile
import zipfile
from pathlib import Path

import numpy as np
from al3d_det.datasets.dsert.dsert_dataset import DSERTTrainingDataset
from cmht_pcd import MODES, member_index, read_cloud
from cmht_thermal import prepare_thermal


class CMHTShardDataset(DSERTTrainingDataset):
    def __init__(self, receipt, cfg, logger):
        meta = json.loads(receipt.read_text())
        self.drive = meta["drive"]
        self.group = meta["group"]
        self.frame_ids = meta["frame_ids"]
        self.suppress_event = True
        self.suppress_radar = self.drive != "dusk_clear_0"
        if list(cfg.DATA_CONFIG.SWEEP_COUNT) != [0, 0]:
            raise ValueError("CMHT scratch files require single-frame reads")
        archive = receipt.parent / ("{}-{}.zip".format(self.drive, meta["group"]))
        digest = hashlib.sha256()
        with archive.open("rb") as stream:
            for buf in iter(lambda: stream.read(4*1024*1024), b""):
                digest.update(buf)
        if digest.hexdigest() != meta["sha256"]:
            raise ValueError("Target shard digest mismatch")
        self.zip = zipfile.ZipFile(str(archive))
        paths, self.streams = member_index(self.zip)
        active = set(MODES) - ({"radar"} if self.suppress_radar else set())
        if any(sorted(self.streams[k]) != self.frame_ids for k in active):
            raise ValueError("Sensor IDs differ from shard receipt")
        self.temp = tempfile.TemporaryDirectory(dir="/tmp")
        root = Path(self.temp.name)
        self.files = root / "processed_data" / self.drive
        self.files.mkdir(parents=True)
        split = root / "ImageSets/final/val.txt"
        split.parent.mkdir(parents=True)
        split.write_text(self.drive + "\n")
        calibration = {"Livox": {}}
        for camera, src in (("RGB_L", "front"), ("Thermal_L", "ir")):
            cam = json.loads(self.zip.read(paths["calib/camera/{}.json".format(src)]).decode())
            calibration["Livox"][camera] = np.asarray(cam["extrinsic"]).reshape(4, 4)
            calibration[camera] = {"intrinsic": np.asarray(cam["intrinsic"]).reshape(3, 3)}
        if not self.suppress_radar:
            calibration["Radar"] = {"Thermal_L": calibration["Livox"]["Thermal_L"]}
        sensors = {"livox_path": self.drive + "/lidar.npy", "rgb_left_path": self.drive + "/rgb.png",
                   "thermal_left_path": self.drive + "/ir.png"}
        if not self.suppress_radar:
            sensors["radar_path"] = self.drive + "/radar.npy"
        infos = []
        for i, frame in enumerate(self.frame_ids):
            names, boxes = [], []
            for obj in json.loads(self.zip.read(self.streams["label"][frame]).decode()):
                name = obj["obj_type"]
                if name in ("Truck", "Car", "Bus", "LongVehicle", "Van"):
                    name = "Vehicle"
                elif name != "Pedestrian":
                    continue
                psr = obj["psr"]
                boxes.append([psr[k][a] for k in ("position", "scale") for a in "xyz"] + [psr["rotation"]["z"]])
                names.append(name)
            infos.append(dict(sample_idx=i, original_frame=frame, sequence_len=len(self.frame_ids),
                              sequence_name=self.drive, pose=np.eye(4), sensor=sensors, calibration=calibration,
                              annos=dict(name=np.asarray(names, dtype=str),
                                         gt_boxes_livox=np.asarray(boxes, dtype=np.float32).reshape(-1, 7))))
        with (self.files / "label.pkl").open("wb") as stream:
            pickle.dump({"info": infos, "meta": {}}, stream, protocol=4)
        super().__init__(cfg.DATA_CONFIG, cfg.CLASS_NAMES, str(root), training=False, logger=logger)
        if [info["original_frame"] for info in self.infos] != self.frame_ids:
            raise ValueError("Loader changed eligible frame ordering")

    def __getitem__(self, idx):
        frame = self.frame_ids[idx]
        for camera in ("rgb", "ir"):
            (self.files / (camera + ".png")).write_bytes(self.zip.read(self.streams[camera][frame]))
        for mode, attribute in (("lidar", "intensity"), ("radar", "doppler")):
            if mode == "radar" and self.suppress_radar:
                continue
            points, _ = read_cloud(self.zip.read(self.streams[mode][frame]))
            fields = ("x", "y", "z", attribute)
            array = np.empty(len(points), dtype=[(k, "<f4") for k in fields])
            for i, name in enumerate(fields):
                array[name] = points[:, i]
            np.save(str(self.files / (mode + ".npy")), array, allow_pickle=False)
        return prepare_thermal(super().__getitem__(idx))

    def close(self):
        self.zip.close()
        self.temp.cleanup()
