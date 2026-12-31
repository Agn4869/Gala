from pathlib import Path
import hashlib
import zipfile

ROOT = Path(__file__).resolve().parent
ORIN = ['entry.sh','motion.sh','taichi.npz','shanshenbu.npz']
FILES = ['README.md','G1启动.cmd','console.py','package.py','FIELD.md',
         'record/diagnose_g1_topics.py','record/g1_lowstate_record.py',
         'record/visualize_g1_lowstate.py','record/requirements-visualization.txt',
         *['orin/'+f for f in ORIN+['SHA256SUMS']]]

def verify():
    manifest = ROOT/'orin/SHA256SUMS'
    hashes = {name: digest for digest,name in
              (line.split() for line in manifest.read_text('ascii').splitlines())}
    if set(hashes) != set(ORIN):
        raise ValueError('Unexpected checksum manifest')
    for name in ORIN:
        data = (ROOT/'orin'/name).read_bytes()
        if hashlib.sha256(data).hexdigest() != hashes[name]:
            raise ValueError('Checksum mismatch: '+name)
        print(name, 'OK')

def pack():
    verify()
    out = ROOT/'dist'
    out.mkdir(exist_ok=True)
    lines = []
    for title, subset in [('G1-Desktop',FILES),('G1-Orin',[f for f in FILES if f.startswith('orin/')])]:
        path = out/(title+'-v1.0.zip')
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
            for name in subset:
                target = ('G1-Desktop/'+name if title=='G1-Desktop'
                          else 'G1_Orin_Deploy/'+Path(name).name)
                meta = zipfile.ZipInfo(target, (2026,12,14,0,0,0))
                meta.create_system = 3
                meta.external_attr = (0o100755 if name.endswith('.sh') else 0o100644)<<16
                data = (ROOT/name).read_bytes()
                if not name.startswith('orin/'):
                    data = data.replace(b'\r\n', b'\n')
                    if name.endswith('.cmd'):
                        data = data.replace(b'\n', b'\r\n')
                z.writestr(meta,data,compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(path) as z:
            if z.testzip() is not None:
                raise ValueError('Bad archive')
        lines.append(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+path.name)
        print(path)
    (out/'SHA256SUMS.txt').write_bytes(('\n'.join(lines)+'\n').encode('ascii'))

if __name__ == '__main__':
    pack()
