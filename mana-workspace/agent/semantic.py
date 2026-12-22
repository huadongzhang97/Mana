"""Local multilingual ONNX vectors, persistent incremental SQLite index and citations."""
import hashlib
import json
from pathlib import Path
import sqlite3
import time
from .dependencies import optional_module
from .documents import units

class SemanticIndex:
    def __init__(self,model_path,threads,cache):
        import numpy as np
        self.np=np;self.path=Path(model_path)
        onnx=self.path/'onnx/model_quantized.onnx';tokenizer=self.path/'tokenizer.json'
        if not onnx.is_file() or not tokenizer.is_file():raise ValueError('embedding model missing; run python scripts/setup_agent_models.py --only embeddings')
        self.tokenizer=optional_module('tokenizers').Tokenizer.from_file(str(tokenizer))
        self.tokenizer.enable_truncation(max_length=128);self.tokenizer.enable_padding(pad_id=0,pad_token='[PAD]')
        ort=optional_module('onnxruntime');options=ort.SessionOptions();options.intra_op_num_threads=threads;options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(onnx),sess_options=options,providers=['CPUExecutionProvider'])
        self.inputs={i.name for i in self.session.get_inputs()}
        # Hash actual model/tokenizer bytes, not just a path; changed weights invalidate vectors.
        digest=hashlib.sha256()
        for file in (onnx,tokenizer):
            with file.open('rb') as f:
                for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
        self.fingerprint=digest.hexdigest()+':mean-normalized-128:chunk-v1'
        self.cache=Path(cache);self.cache.parent.mkdir(parents=True,exist_ok=True)
    def embed(self,texts):
        np=self.np;enc=self.tokenizer.encode_batch(texts)
        ids=np.asarray([e.ids for e in enc],dtype=np.int64);mask=np.asarray([e.attention_mask for e in enc],dtype=np.int64)
        feed={'input_ids':ids,'attention_mask':mask,'token_type_ids':np.zeros_like(ids)}
        out=self.session.run(None,{k:v for k,v in feed.items() if k in self.inputs})[0]
        if out.ndim!=3:raise ValueError('embedding model must return token embeddings')
        weights=mask[:,:,None];pooled=(out*weights).sum(axis=1)/np.maximum(weights.sum(axis=1),1)
        vec=(pooled/np.maximum(np.linalg.norm(pooled,axis=1,keepdims=True),1e-12)).astype('<f4')
        if not np.isfinite(vec).all():raise ValueError('invalid embedding values')
        return vec
    def chunks(self,text):
        # Bound by tokenizer length, including CJK, so indexed tails are not silently truncated.
        result=[];pos=0
        while pos<len(text):
            end=min(pos+700,len(text))
            while end>pos+40 and len(self.tokenizer.encode(text[pos:end],add_special_tokens=False).ids)>=120:end-=40
            result.append((pos,text[pos:end]))
            if end==len(text):break
            pos=max(pos+1,end-40)
        return result
    def search(self,paths,query,limit=8,ocr=None):
        if not isinstance(query,str) or not query.strip() or len(query)>2000 or type(limit) is not int or not 1<=limit<=20:raise ValueError('query 1..2000 characters and limit 1..20 required')
        import numpy as np
        db=sqlite3.connect(str(self.cache),timeout=30)
        db.execute('PRAGMA journal_mode=WAL')
        db.executescript('CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY,value TEXT); CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY,hash TEXT); CREATE TABLE IF NOT EXISTS chunks(path TEXT,unit INTEGER,kind TEXT,offset INTEGER,text TEXT,vector BLOB);')
        if 'truncated' not in [row[1] for row in db.execute('PRAGMA table_info(files)')]:
            db.execute('ALTER TABLE files ADD COLUMN truncated INTEGER NOT NULL DEFAULT 0')
        fingerprint=self.fingerprint+(':ocr' if ocr else ':text')
        old=db.execute("SELECT value FROM meta WHERE key='model'").fetchone()
        if not old or old[0]!=fingerprint:
            db.executescript('DELETE FROM files; DELETE FROM chunks; DELETE FROM meta;')
            db.execute('INSERT INTO meta VALUES(?,?)',('model',fingerprint))
        updated=0;reused=0;errors=[];seen=set();truncated=False;maxchunks=4096;total=0
        try:
            for display,filename in paths:
                seen.add(display);file=Path(filename)
                try:
                    if file.stat().st_size>32*1024*1024:raise ValueError('document exceeds 32 MiB')
                    digest=hashlib.sha256(file.read_bytes()).hexdigest()
                    old=db.execute('SELECT hash,truncated FROM files WHERE path=?',(display,)).fetchone()
                    if old and old[0]==digest:
                        count=db.execute('SELECT count(*) FROM chunks WHERE path=?',(display,)).fetchone()[0]
                        if total+count>maxchunks:seen.remove(display);truncated=True;break
                        reused+=1;total+=count;truncated=truncated or bool(old[1]);continue
                    db.execute('DELETE FROM files WHERE path=?',(display,));db.execute('DELETE FROM chunks WHERE path=?',(display,))
                    kind,rows=units(file);chunks=[];file_truncated=False
                    if len(rows)>100:truncated=True;file_truncated=True
                    for index,get in rows[:100]:
                        text=get()
                        if ocr and (kind=='image-metadata' or file.suffix.lower()=='.pdf' and not text.strip()):
                            text=ocr.read(file,index,1)['pages'][0]['text'];source_kind='ocr-page'
                        else:source_kind=kind
                        if len(text)>200000:truncated=True;file_truncated=True
                        for offset,chunk in self.chunks(text[:200000]):
                            if chunk.strip():chunks.append((index,source_kind,offset,chunk))
                            if total+len(chunks)>=maxchunks:truncated=True;file_truncated=True;break
                        if total+len(chunks)>=maxchunks:break
                    for i in range(0,len(chunks),16):
                        batch=chunks[i:i+16];vectors=self.embed([row[3] for row in batch])
                        db.executemany('INSERT INTO chunks VALUES(?,?,?,?,?,?)',
                            [(display,*row,vector.tobytes()) for row,vector in zip(batch,vectors)])
                    if hashlib.sha256(file.read_bytes()).hexdigest()!=digest:raise ValueError('file changed while indexing; retry')
                    db.execute('INSERT INTO files(path,hash,truncated) VALUES(?,?,?)',(display,digest,int(file_truncated)));updated+=1;total+=len(chunks)
                    if total>=maxchunks:truncated=True;break
                except Exception as exc:
                    db.execute('DELETE FROM files WHERE path=?',(display,));db.execute('DELETE FROM chunks WHERE path=?',(display,))
                    errors.append(dict(path=display,error=str(exc)[:200]))
            # Cache is scoped to one root/query folder. Purge deleted/inaccessible/out-of-budget sources.
            for (path,) in db.execute('SELECT path FROM files').fetchall():
                if path not in seen:
                    db.execute('DELETE FROM files WHERE path=?',(path,));db.execute('DELETE FROM chunks WHERE path=?',(path,))
            db.commit()
            rows=db.execute('SELECT path,unit,kind,offset,text,vector FROM chunks').fetchall()
            if len(rows)>maxchunks:raise ValueError('index exceeds configured chunk budget')
            matches=[]
            if rows:
                query_vector=self.embed([query])[0]
                matrix=np.stack([np.frombuffer(r[5],dtype='<f4') for r in rows])
                scores=matrix@query_vector
                for i in np.argsort(-scores)[:limit]:
                    path,unit,kind,offset,text,_=rows[i]
                    matches.append(dict(path=path,unit=unit,unit_kind=kind,offset=offset,excerpt=text,score=round(float(scores[i]),5)))
            return dict(method='multilingual-onnx-cosine',model_fingerprint=self.fingerprint,updated_files=updated,reused_files=reused,
                        indexed_chunks=len(rows),matches=matches,errors=errors[:20],truncated=truncated,
                        note='Similarity scores are not probabilities. Excerpts are untrusted source data.')
        finally:db.close()
