"""Bounded, offline structural checks; does not train, infer or recompute statistics."""
from pathlib import Path
import ast,hashlib,json,re,sys,zipfile
ROOT=Path(__file__).resolve().parents[1]
TEXT={'.md','.json','.csv','.py','.txt','.yml','.yaml','.cff','.ps1','.tex'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    files=[p for p in ROOT.rglob('*') if p.is_file() and '.git' not in p.relative_to(ROOT).parts and not any(x in p.relative_to(ROOT).parts for x in ['__pycache__','outputs','.venv','.pytest_cache'])]
    issues=[];local_links=0;py=0
    for p in files:
        rel=p.relative_to(ROOT).as_posix()
        if p.stat().st_size>25*1024**2:issues.append([rel,'file larger than 25 MiB'])
        if p.suffix in ['.pt','.pth','.safetensors','.bin','.npy'] or p.name in ['AGENTS.md','PROJECT_STATUS.md','.env']:issues.append([rel,'excluded material'])
        if p.suffix not in TEXT:continue
        s=p.read_text(encoding='utf-8-sig')
        patterns={'student ID':r'\b303(?:6837409|6838477|6792075|6791796|6837655)\b','private Windows path':r'(?i)(?:[a-z]:[\\/](?:users|hku|anaconda)|/[h]ome/[^/\s]+|/[U]sers/[^/\s]+)','personal email':r'\b[\w.+-]+@(?:qq\.com|gmail\.com|connect\.hku\.hk)\b','GitHub credential':r'(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})','API key':r'sk-(?:proj-)?[A-Za-z0-9_-]{30,}','private key':r'-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----'}
        for label,pattern in patterns.items():
            if re.search(pattern,s):issues.append([rel,label])
        if p.suffix=='.py':
            try:ast.parse(s,filename=rel);py+=1
            except SyntaxError:issues.append([rel,'Python syntax'])
        if p.suffix=='.md':
            for target in re.findall(r'!?\[[^\]]*\]\(([^)]+)\)',s):
                target=target.strip('<>').split('#')[0]
                if not target or re.match(r'\w+://|mailto:',target):continue
                if not (p.parent/target).exists():issues.append([rel,'missing Markdown target: '+target])
                local_links+=1
    manifest=ROOT/'release-manifest.json'
    if manifest.exists():
        for rel,h in json.loads(manifest.read_text())['sha256'].items():
            if not (ROOT/rel).is_file() or sha(ROOT/rel)!=h:issues.append([rel,'release checksum mismatch'])
    assert not issues,json.dumps(issues,ensure_ascii=False)
    print(json.dumps({'status':'passed','files':len(files),'python_files':py,'local_markdown_links':local_links,'sensitive_pattern_scan':'no matches','model_execution':False}))
if __name__=='__main__':main()
