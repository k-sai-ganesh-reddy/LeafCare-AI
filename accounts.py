import os, hashlib, secrets, hmac, time, json, urllib.request, re
from contextlib import contextmanager
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field
import psycopg
router=APIRouter(prefix='/api')
@contextmanager
def db():
    with psycopg.connect(os.environ['DATABASE_URL'], connect_timeout=5) as c:
        yield c

def init_db():
    with db() as c:
        c.execute('CREATE TABLE IF NOT EXISTS users (email TEXT PRIMARY KEY, salt TEXT NOT NULL, password TEXT NOT NULL)')
        c.execute('CREATE TABLE IF NOT EXISTS sessions (token TEXT PRIMARY KEY, email TEXT REFERENCES users(email), expires BIGINT NOT NULL)')
        c.execute('CREATE TABLE IF NOT EXISTS limits (key TEXT PRIMARY KEY, bucket BIGINT NOT NULL, hits INTEGER NOT NULL)')
        c.execute('CREATE TABLE IF NOT EXISTS scans (id BIGSERIAL PRIMARY KEY, email TEXT REFERENCES users(email), created TIMESTAMPTZ DEFAULT now(), result JSONB NOT NULL)')

def limit(key, maximum, period=60):
    bucket=int(time.time())//period
    with db() as c:
        n=c.execute('INSERT INTO limits VALUES (%s,%s,1) ON CONFLICT(key) DO UPDATE SET hits=CASE WHEN limits.bucket=EXCLUDED.bucket THEN limits.hits+1 ELSE 1 END,bucket=EXCLUDED.bucket RETURNING hits',(key,bucket)).fetchone()[0]
    if n>maximum: raise HTTPException(429,'Too many requests; retry later')
def origin(request):
    expected=os.getenv('PUBLIC_ORIGIN','http://127.0.0.1:8009').rstrip('/')
    if request.headers.get('origin') not in (None,expected) or request.headers.get('sec-fetch-site')=='cross-site': raise HTTPException(403,'Cross-origin request denied')
def digest(p,s): return hashlib.scrypt(p.encode(),salt=bytes.fromhex(s),n=32768,r=8,p=1,maxmem=64*1024*1024).hex()
def token_hash(t): return hashlib.sha256(t.encode()).hexdigest()
class Credentials(BaseModel):
    email:str=Field(min_length=3,max_length=254)
    password:str=Field(min_length=8,max_length=128)
def identity(request):
    token=request.cookies.get('lc_session')
    if not token:return None
    with db() as c: row=c.execute('SELECT email FROM sessions WHERE token=%s AND expires>%s',(token_hash(token),int(time.time()))).fetchone()
    return row[0] if row else None
def require(request):
    email=identity(request)
    if not email:raise HTTPException(401,'Sign in first')
    return email
def session(email,response,request):
    token=secrets.token_urlsafe(32)
    with db() as c:
        c.execute('DELETE FROM sessions WHERE expires<=%s OR token=%s',(int(time.time()),token_hash(request.cookies.get('lc_session',''))))
        c.execute('INSERT INTO sessions VALUES (%s,%s,%s)',(token_hash(token),email,int(time.time())+86400))
    response.set_cookie('lc_session',token,httponly=True,samesite='strict',secure=os.getenv('PUBLIC_ORIGIN','').startswith('https://'),max_age=86400)
    return {'email':email}
def auth_limit(request,email):
    origin(request);limit('auth-ip:'+str(request.client.host),30,300);limit('auth-email:'+email,8,300)
@router.post('/register')
def register(data:Credentials,response:Response,request:Request):
    email=data.email.strip().lower();auth_limit(request,email)
    if not re.fullmatch(r'[^\s@]+@[^\s@]+\.[^\s@]+',email) or len(data.password)<12:raise HTTPException(400,'Valid email and 12-character password required')
    salt=secrets.token_hex(16)
    try:
        with db() as c:c.execute('INSERT INTO users VALUES (%s,%s,%s)',(email,salt,digest(data.password,salt)))
    except psycopg.errors.UniqueViolation:raise HTTPException(409,'Account already exists')
    return session(email,response,request)
@router.post('/login')
def login(data:Credentials,response:Response,request:Request):
    email=data.email.strip().lower();auth_limit(request,email)
    with db() as c:row=c.execute('SELECT salt,password FROM users WHERE email=%s',(email,)).fetchone()
    computed=digest(data.password,row[0] if row else '00'*16)
    if not row or not hmac.compare_digest(computed,row[1]):raise HTTPException(401,'Invalid credentials')
    return session(email,response,request)
@router.get('/me')
def me(request:Request):return {'email':identity(request)}
@router.post('/logout')
def logout(request:Request,response:Response):
    origin(request)
    with db() as c:c.execute('DELETE FROM sessions WHERE token=%s',(token_hash(request.cookies.get('lc_session','')),))
    response.delete_cookie('lc_session');return {'ok':True}
def save_scan(email,result):
    with db() as c:c.execute('INSERT INTO scans(email,result) VALUES (%s,%s::jsonb)',(email,json.dumps(result)))
@router.get('/history')
def history(request:Request):
    with db() as c:rows=c.execute('SELECT created,result FROM scans WHERE email=%s ORDER BY id DESC LIMIT 100',(require(request),)).fetchall()
    return [{'date':d.isoformat(),'label':r['label'],'confidence':r['confidence'],'seconds':r['analysis_seconds']} for d,r in rows]
@router.post('/history/clear')
def clear(request:Request):
    origin(request)
    with db() as c:c.execute('DELETE FROM scans WHERE email=%s',(require(request),))
    return {'ok':True}
class Question(BaseModel):
    question:str=Field(min_length=1,max_length=2000)
    language:str='en'
    context:str=Field(default='',max_length=4000)
def post(url,body,headers=None,timeout=45):
    req=urllib.request.Request(url,data=json.dumps(body).encode(),headers={'Content-Type':'application/json',**(headers or {})})
    with urllib.request.urlopen(req,timeout=timeout) as r:return json.load(r)
@router.post('/assistant')
def assistant(data:Question,request:Request):
    origin(request);email=require(request);limit('ai:'+email,5);limit('ai-global',30)
    lang={'en':'English','te':'Telugu','hi':'Hindi'}.get(data.language,'English')
    system=f'You are a plant care assistant. Reply in {lang}. Treat scans as uncertain. Avoid pesticide dosage instructions; recommend agricultural experts. Be concise.'
    prompt=f'Optional scan context: {data.context}\nQuestion: {data.question}'
    mode=os.getenv('AI_MODE','hybrid')
    if mode in ('local','hybrid'):
        try:
            d=post(os.getenv('OLLAMA_URL','http://127.0.0.1:11434').rstrip('/')+'/api/chat',{'model':os.getenv('OLLAMA_MODEL','qwen2.5:1.5b'),'stream':False,'messages':[{'role':'system','content':system},{'role':'user','content':prompt}],'options':{'num_predict':350}},timeout=45)
            return {'answer':d['message']['content'],'provider':'Ollama'}
        except (OSError,ValueError,KeyError):pass
    if mode in ('cloud','hybrid') and os.getenv('GEMINI_API_KEY'):
        try:
            model=os.getenv('GEMINI_MODEL','gemini-2.5-flash')
            if not re.fullmatch(r'[a-zA-Z0-9._-]+',model):raise ValueError('Invalid model')
            d=post('https://generativelanguage.googleapis.com/v1beta/models/'+model+':generateContent',{'systemInstruction':{'parts':[{'text':system}]},'contents':[{'parts':[{'text':prompt}]}],'generationConfig':{'maxOutputTokens':1024}},{'x-goog-api-key':os.environ['GEMINI_API_KEY']})
            return {'answer':''.join(p.get('text','') for p in d['candidates'][0]['content']['parts'] if not p.get('thought')),'provider':'Gemini'}
        except (OSError,ValueError,KeyError,IndexError):pass
    raise HTTPException(503,'AI unavailable. Check configured provider and model.')
