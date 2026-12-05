"""Offline fixtures. HTTP responses are injected and no sockets are opened."""
from io import BytesIO
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
import zlib

from bulk_io import (Budget, digest, manifest, put_json, read_http, storage_check,
                     unpack, verify_complete, verify_file)
from run_bulk import existing, missing_segments, saved

URL = 'https://fixture.invalid/archive'


class Body(BytesIO):
    def read(self,size,decode_content=False):
        return super().read(size)


class Response:
    def __init__(self,status,headers,data):
        self.status_code,self.headers,self.raw=status,headers,Body(data)
    def __enter__(self):
        return self
    def __exit__(self,*args):
        self.raw.close()


class Fixtures(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.budget=Budget(self.root/'network.json',100)

    def response(self,status=206,range_value='bytes 4-6/90',data=b'abc'):
        return lambda *a,**k:Response(status,{'Content-Range':range_value},data)

    def test_exact_range(self):
        self.assertEqual(read_http(self.budget,URL,3,(4,7,90),open_http=self.response()),b'abc')
        self.assertEqual(self.budget.total,3)

    def test_wrong_content_range(self):
        with self.assertRaisesRegex(ValueError,'Content-Range'):
            read_http(self.budget,URL,3,(4,7,90),open_http=self.response(range_value='bytes 4-6/91'))

    def test_whole_archive_rejected(self):
        with self.assertRaisesRegex(ValueError,'HTTP status 200'):
            read_http(self.budget,URL,3,(4,7,90),open_http=self.response(status=200))
        self.assertEqual(self.budget.total,0)

    def test_interruption_is_charged(self):
        with self.assertRaisesRegex(ValueError,'truncated'):
            read_http(self.budget,URL,3,(4,7,90),open_http=self.response(data=b'ab'))
        self.assertEqual(Budget(self.root/'network.json',100).total,2)

    def test_corrupt_crc(self):
        name=b'drive/lidar/1.pcd'
        value=b'abc'
        crc=zlib.crc32(value)
        header=struct.pack('<4s5H3I2H',b'PK\x03\x04',20,0,0,0,0,crc,3,3,len(name),0)
        receipt=dict(start=4,end_exclusive=4+len(header+name+value),name=name.decode(),
                     flags=0,method=0,file_size=3,compress_size=3,crc32=crc)
        self.assertEqual(unpack(header+name+value,4,receipt),value)
        with self.assertRaisesRegex(ValueError,'CRC mismatch'):
            unpack(header+name+b'xyz',4,receipt)

    def test_wrong_sha(self):
        path=self.root/'member'
        saved(path,b'xyz')
        with self.assertRaisesRegex(ValueError,'SHA-256'):
            verify_file(path,dict(size=3,sha256=digest(b'abc')))

    def test_partial_recovery_and_no_duplicate(self):
        members=[dict(name=str(i)) for i in range(5)]
        for i in (0,2):
            saved(self.root/str(i),b'abc')
        def present(m):
            return existing(self.root/m['name'],3,digest(b'abc'))
        self.assertEqual([[m['name'] for m in seg] for seg in missing_segments(members,present)],[['1'],['3','4']])
        saved(self.root/'4',b'abc')
        self.assertEqual([[m['name'] for m in seg] for seg in missing_segments(members,present)],[['1'],['3']])

    def test_network_and_storage_caps(self):
        with self.assertRaisesRegex(ValueError,'Transfer budget'):
            read_http(self.budget,URL,100,open_http=self.response())
        with self.assertRaisesRegex(ValueError,'storage budget'):
            storage_check(self.root,101,100,0,str(self.root))
        with self.assertRaisesRegex(ValueError,'disk floor'):
            storage_check(self.root,0,100,10**30,str(self.root))

    def test_manifest_mismatch(self):
        path=self.root/'plan'
        put_json(path,dict(frames=3))
        self.assertEqual(manifest(path,digest(path.read_bytes())),dict(frames=3))
        with self.assertRaisesRegex(ValueError,'Manifest'):
            manifest(path,'wrong')

    def test_immutable_completed_shard(self):
        put_json(self.root/'complete.json',dict(plan_sha256='plan',files={'sensor':dict(size=3,sha256=digest(b'abc'))}))
        path=self.root/'sensor'
        saved(path,b'abc')
        with self.assertRaisesRegex(ValueError,'immutable'):
            verify_complete(self.root,'plan')
        (self.root/'complete.json').chmod(0o400)
        verify_complete(self.root,'plan')
        with self.assertRaisesRegex(ValueError,'SHA-256'):
            saved(path,b'xyz')
        with self.assertRaisesRegex(ValueError,'immutable'):
            verify_complete(self.root,'changed')


if __name__=='__main__':
    unittest.main(verbosity=2)
