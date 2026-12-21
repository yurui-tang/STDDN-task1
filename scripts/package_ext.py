"""Private thesis evidence bundle. Run in clean repository after committing the release."""
from pathlib import Path, PurePosixPath
import sys,io,subprocess,zipfile,shutil,tempfile,os


def git(*args):return subprocess.check_output(['git',*args])


def package(base,desktop):
    assert __debug__ and not git('status','--porcelain'), 'Only package the committed tree'
    revision=git('rev-parse','HEAD').decode().strip(); assert revision==git('rev-parse','origin/main').decode().strip()
    stem='STDDN_V22_补充实验与投稿证据';name='STDDN_V22_补充实验与完整数据.zip'
    files=[stem+ext for ext in ['.docx','.pdf']]
    assert all((base/f).is_file() and not (desktop/f).exists() for f in files)
    assert not (desktop/name).exists()
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        tmp=Path(tmp);dest=tmp/name
        with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5,allowZip64=True) as z:
            for f in files:z.write(base/f,f)
            z.writestr('先读我.txt','STDDN V22 补充实验｜私人研究资料，请勿直接公开第三方权重和轨迹。\r\n先读随包 PDF 或 Word。数据复核：打开 source/docs/REPRODUCE_V22_EXT.md。\r\n代码版本：'+revision+'\r\n目录：evidence 为原始数据、训练库、权重与日志；source 为源码和正式结果表；figures 为英文 PNG、SVG 和 PDF。\r\nsp.first.log 是首轮 GC 成功和 UCY 导出失败的记录，sp.log 是修复后重跑的记录。\r\n')
            with zipfile.ZipFile(io.BytesIO(git('archive','--format=zip','HEAD','src','scripts','docs','README.md','.gitattributes'))) as repo:
                for f in repo.namelist():
                    if not f.endswith('/'):z.writestr('source/'+f,repo.read(f))
            for f in sorted((base/'figures').glob('*.*')):
                if f.suffix in ['.svg','.pdf','.png']:z.write(f,'figures/'+f.name)
            logs='bench cold dd factor fit replay route clean sp sp.first'.split()
            for log in logs:z.write(base/(log+'.log'),'evidence/'+log+'.log')
            for top in ['inputs','primary','run','spout']:
                for f in sorted((base/top).rglob('*')):
                    if f.is_file() and f.name!='.DS_Store' and '__pycache__' not in f.parts:
                        assert f.suffix.lower() in ['.pt','.pth','.json','.jsonl','.npy','.npz','.py','.yaml','.txt','.csv'],f
                        z.write(f,'evidence/'+f.relative_to(base).as_posix())
        with zipfile.ZipFile(dest) as z:
            names=z.namelist();assert len(names)==len(set(names))
            for f in names:
                p=PurePosixPath(f);assert '..' not in p.parts and not p.is_absolute() and p.name not in ['.env','id_rsa','id_ed25519','credentials','config.ini']
                assert p.suffix.lower() not in ('.pem','.key','.sha256','.tgz','.tar','.zip') and not any(t in f for t in ['proof_view','~$','/debug_cpu.py'])
            assert len([p for p in names if p.startswith('evidence/') and p.endswith('.npz')])>=150
            assert len([p for p in names if p.startswith('figures/')])==18
            assert all('source/'+str(p.as_posix()) in names for p in Path('docs/measured_results/v22ext').glob('*.csv'))
            assert z.testzip() is None
            z.extractall(tmp/'test')
        log=base/'archive_check.txt'
        with open(log,'w',encoding='utf8') as destlog:
            subprocess.run([sys.executable,'-X','utf8','scripts/ext_verify.py','../evidence','../recomputed'],cwd=tmp/'test/source',check=True,stdout=destlog,stderr=subprocess.STDOUT)
        print(log.read_text(encoding='utf8').splitlines()[-1],flush=True)
        for f in files:shutil.copy2(base/f,desktop/f)
        shutil.copy2(dest,desktop/name)
        with zipfile.ZipFile(desktop/name) as z: assert z.testzip() is None
        print('Archive validation complete:',len(names),'files,',dest.stat().st_size,'bytes,',revision,flush=True)


if __name__=='__main__':package(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
