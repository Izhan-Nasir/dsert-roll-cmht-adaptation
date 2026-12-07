"""Partition the three development drives and reuse the original shard reader."""
from collections import defaultdict


class FrameView:
    def __init__(self, shard, indices):
        self.shard = shard
        self.indices = indices
        self.frame_ids = [shard.frame_ids[i] for i in indices]
        self.infos = [shard.infos[i] for i in indices]
        self.class_names = shard.class_names
        self.drive, self.group = shard.drive, shard.group
        self.collate_batch, self.suppress_radar = shard.collate_batch, shard.suppress_radar

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.shard[self.indices[index]]


def partition(ids, manifest):
    if set(ids) != set(manifest):
        raise ValueError("Split and mounted drive names differ")
    training, views, signatures = {}, {"train_sample": [], "validation": []}, {}
    for drive, rows in sorted(ids.items()):
        frames = [s.frame_ids[i] for s, i in rows]
        cut = len(frames) - (len(frames)+4)//5
        first = frames[cut]
        expected = {"train": [f for f in frames[:cut] if f < first-100],
                    "buffer": [f for f in frames[:cut] if f >= first-100], "validation": frames[cut:]}
        if manifest[drive] != expected:
            raise ValueError("Mounted split differs from approved frame split on " + drive)
        train = set(expected["train"])
        validation = set(expected["validation"])
        training[drive] = [(s, i) for s, i in rows if s.frame_ids[i] in train]
        sample = set(expected["train"][:64])
        groups = {key: defaultdict(list) for key in views}
        for shard, index in rows:
            frame = shard.frame_ids[index]
            if frame not in train and frame not in validation:
                continue
            split = "train" if frame in train else "validation"
            signature = tuple((shard.streams[k][frame].CRC, shard.streams[k][frame].file_size)
                              for k in ("rgb", "ir", "lidar"))
            if signatures.setdefault(signature, split) != split:
                raise ValueError("Identical sensor file signatures across train and validation")
            if frame in validation:
                groups["validation"][shard].append(index)
            elif frame in sample:
                groups["train_sample"][shard].append(index)
        for key, shards in groups.items():
            views[key].extend(FrameView(shard, indices) for shard, indices in shards.items())
    return training, views
