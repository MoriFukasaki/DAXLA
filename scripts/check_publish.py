"""Check Git publication candidates without printing matched secrets."""
import hashlib,json,re,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT)
APPROVED={'reports/panorama-report/bao-cao-panorama.pdf': '836df9f66e5762871a7affdebf6559760e692d59a339514e3381116b0d2851d6', 'reports/panorama-report/bao-cao-panorama-source.zip': '78bd930658778df4cd8f63539d214bdbeb7198dedc6a2319bc9ff201128753a2'}
private=re.compile(r'(^|/)(?:backups|inputs|models|outputs|output1|data|verification|node_modules|dist|\.venv[^/]*|\.idea|__pycache__|\.env[^/]*|\.yolo-python)(/|$)|\.(?:mp4|webm|mov|mkv|avi|pt|pth|onnx|pem|key|pyc|log|zip)$',re.I)
rules=[re.compile(p,re.I) for p in [r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----',r'postgres(?:ql)?://[^\s/:]+:[^\s@]+@',r'\bnsk_(?:live|test)_[a-zA-Z0-9_-]{12,}',r'\b(?:gh[pousr]_[a-zA-Z0-9]{30,}|github_pat_[a-zA-Z0-9_]{40,})',r'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b',r'\bre_[a-zA-Z0-9_-]{20,}\b']]
names=set(git('ls-files','--cached','--others','--exclude-standard','-z').decode().split('\0'))-{''}
indexed=set(git('ls-files','--cached','-z').decode().split('\0'))
secrets=[]
for path in [*ROOT.glob('.env*'),*ROOT.glob('backups/camroom-web-*/.env*')]:
 if not path.is_file():continue
 for line in path.read_text(encoding='utf-8-sig').splitlines():
  key,_,value=line.partition('=');value=value.strip().strip("\"'")
  if re.search('SECRET|TOKEN|PASSWORD|API_KEY|DATABASE_URL|ACCESS_KEY',key) and len(value)>=8 and 'YOUR-' not in value:secrets.append(value)
failures=[]
for name in sorted(names):
 path=ROOT/name
 if not path.exists():continue
 copies=[path.read_bytes()]
 if name in indexed:copies.append(git('show',':'+name))
 if name in APPROVED:
  if any(hashlib.sha256(data).hexdigest()!=APPROVED[name] for data in copies):failures.append(name+': reviewed report changed')
  continue
 if private.search(name):failures.append(name+': private/generated file')
 for data in copies:
  text=data.decode('utf-8',errors='replace')
  if b'\0' in data:failures.append(name+': unreviewed binary')
  if any(rule.search(text) for rule in rules) or any(value in text for value in secrets):failures.append(name+': secret pattern/value')
for name in ['inputs/example.mp4','models/model.pt','outputs/example.mp4','backups/private.txt','.env.local','.yolo-python']:
 if subprocess.run(['git','check-ignore','--no-index','--quiet',name],cwd=ROOT).returncode:failures.append(name+': missing ignore rule')
if failures:
 print('PUBLISH CHECK FAILED');print('\n'.join(sorted(set(failures))));sys.exit(1)
print(f'PUBLISH CHECK PASS: {len(names)} Git candidate files checked; private media, environments and archive excluded.')
