
import re
import os
import json
import torch
import numpy as np
import torch.nn as nn
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from fastapi import FastAPI, HTTPException, Depends, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel
from typing import Optional
from passlib.context import CryptContext
from jose import JWTError, jwt
from sqlalchemy import create_engine, text
from transformers import AutoTokenizer, AutoModel
from huggingface_hub import hf_hub_download, snapshot_download
from Bio import Entrez, SeqIO

# ── CONFIG ────────────────────────────────────────────────────────────────────
SECRET_KEY    = os.environ.get("SECRET_KEY",    "mpox-genomics-2024")
DB_URL        = os.environ.get("DATABASE_URL",  "")
HF_TOKEN      = os.environ.get("HF_TOKEN",      "")
HF_REPO       = os.environ.get("HF_REPO",       "")
ALGORITHM     = "HS256"
TOKEN_EXPIRE  = 60 * 24
MAX_LENGTH    = 512
DEVICE        = torch.device("cpu")  # Railway free tier has no GPU
MODEL_DIR     = "/tmp/mpox_model"

engine = create_engine(
    DB_URL,
    connect_args={"ssl": {"ssl": {}}},
    pool_pre_ping=True,
    pool_recycle=3600
)

CLADE_DEFINING = {
    "Clade_I":  {68916:"T", 90246:"A", 173457:"G", 182442:"T"},
    "Clade_II": {68916:"C", 90246:"G", 173457:"A", 182442:"C"},
}
IUPAC = {
    "R":["A","G"],"Y":["C","T"],"W":["A","T"],"S":["C","G"],
    "K":["G","T"],"M":["A","C"],"B":["C","G","T"],"D":["A","G","T"],
    "H":["A","C","T"],"V":["A","C","G"],"N":["A","T","C","G"]
}
TRANSITIONS   = {("A","G"),("G","A"),("C","T"),("T","C")}
TRANSVERSIONS = {("A","C"),("A","T"),("G","C"),("G","T"),
                 ("C","A"),("T","A"),("C","G"),("T","G")}
ROLES = {
    "admin":      ["manage_users","view_all","delete","upload","view_own"],
    "researcher": ["upload","view_own","view_all"],
    "viewer":     ["view_all"],
}

state = {
    "model":None,"tokenizer":None,
    "label_map":None,"ref_seq":None,"ready":False
}

class DNABERTClassifier(nn.Module):
    def __init__(self, num_classes, dropout=0.1):
        super().__init__()
        self.encoder    = AutoModel.from_pretrained(
                            os.path.join(MODEL_DIR, "encoder"))
        hidden_size     = self.encoder.config.hidden_size
        self.drop1      = nn.Dropout(dropout)
        self.linear1    = nn.Linear(hidden_size, 256)
        self.activation = nn.GELU()
        self.drop2      = nn.Dropout(dropout)
        self.linear2    = nn.Linear(256, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs      = self.encoder(input_ids=input_ids,
                                    attention_mask=attention_mask)
        token_embeds = outputs.last_hidden_state
        mask         = attention_mask.unsqueeze(-1).float()
        pooled       = (token_embeds * mask).sum(1) / mask.sum(1)
        x            = self.drop1(pooled)
        x            = self.linear1(x)
        x            = self.activation(x)
        x            = self.drop2(x)
        return self.linear2(x)

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Downloading model from HuggingFace Hub...")
    os.makedirs(MODEL_DIR, exist_ok=True)

    snapshot_download(
        repo_id   = HF_REPO,
        local_dir = MODEL_DIR,
        token     = HF_TOKEN
    )
    print("Model downloaded")

    state["tokenizer"] = AutoTokenizer.from_pretrained(
        os.path.join(MODEL_DIR, "encoder"))

    with open(os.path.join(MODEL_DIR, "label_map.json")) as f:
        state["label_map"] = {int(k):v for k,v in json.load(f).items()}

    model = DNABERTClassifier(num_classes=len(state["label_map"]))
    model.load_state_dict(torch.load(
        os.path.join(MODEL_DIR, "best_model.pt"),
        map_location=DEVICE, weights_only=False))
    model.to(DEVICE).eval()
    state["model"] = model

    print("Fetching reference genome...")
    Entrez.email = "genomics@mpox.com"
    handle       = Entrez.efetch(db="nucleotide", id="NC_063383.1",
                                  rettype="fasta", retmode="text")
    from Bio import SeqIO
    record       = SeqIO.read(handle, "fasta")
    handle.close()
    state["ref_seq"] = str(record.seq).upper()
    state["ready"]   = True
    print("Server ready")
    yield
    print("Shutting down")

pwd_context   = CryptContext(schemes=["bcrypt"], deprecated="auto")
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")

def hash_password(p):      return pwd_context.hash(p)
def verify_password(p, h): return pwd_context.verify(p, h)
def create_token(data):
    payload      = data.copy()
    payload["exp"] = datetime.utcnow() + timedelta(minutes=TOKEN_EXPIRE)
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)

def get_current_user(token: str = Depends(oauth2_scheme)):
    try:
        payload  = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        user_id  = payload.get("id")
        role     = payload.get("role", "viewer")
        if not username:
            raise HTTPException(status_code=401, detail="Invalid token")
        return {"username":username,"id":user_id,"role":role}
    except JWTError:
        raise HTTPException(status_code=401, detail="Invalid token")

def require_permission(permission: str):
    def checker(user=Depends(get_current_user)):
        role  = user.get("role","viewer")
        perms = ROLES.get(role,[])
        if permission not in perms:
            raise HTTPException(status_code=403,
                detail=f"Access denied — role {role} cannot {permission}")
        return user
    return checker

def clean_seq(seq):
    seq = seq.upper().strip()
    seq = re.sub(r"\s+","",seq)
    seq = seq.replace("U","T")
    seq = re.sub(r"[RYWSKMBDHV]","N",seq)
    return seq

def predict_clade(seq):
    clean = clean_seq(seq)
    kmers = " ".join([clean[i:i+6] for i in range(len(clean)-6+1)])
    enc   = state["tokenizer"](
        kmers,padding="max_length",truncation=True,
        max_length=MAX_LENGTH,return_tensors="pt")
    with torch.no_grad():
        logits = state["model"](
            enc["input_ids"].to(DEVICE),
            enc["attention_mask"].to(DEVICE))
    probs    = torch.softmax(logits,dim=-1)[0]
    pred_idx = torch.argmax(probs).item()
    return state["label_map"][pred_idx], round(probs[pred_idx].item(),4)

def detect_mutations(sample_seq):
    ref_seq   = state["ref_seq"]
    mutations = []
    min_len   = min(len(sample_seq),len(ref_seq))
    for i in range(min_len):
        ref = ref_seq[i]
        alt = sample_seq[i].upper()
        if ref==alt or alt in ("-","."):
            continue
        if alt in IUPAC:
            mut_type = "candidate" if ref in IUPAC[alt] else "definite"
        elif alt in "ATCG":
            pair     = (ref,alt)
            mut_type = ("transition"   if pair in TRANSITIONS   else
                        "transversion" if pair in TRANSVERSIONS else "unknown")
        else:
            continue
        mutations.append({"position":i+1,"ref_base":ref,"alt_base":alt,
                          "notation":f"{ref}{i+1}{alt}","type":mut_type})
    return mutations

def check_clade_muts(mutations, clade):
    if clade not in CLADE_DEFINING:
        return {}
    sample_map = {m["position"]:m["alt_base"] for m in mutations}
    return {f"{pos}{base}":("Present" if sample_map.get(pos)==base else "Absent")
            for pos,base in CLADE_DEFINING[clade].items()}

def parse_fasta(content):
    lines = content.strip().split("\n")
    name  = ""
    seq   = []
    for line in lines:
        if line.startswith(">"):
            name = line[1:].strip()
        else:
            seq.append(line.strip())
    return name,"".join(seq)

app = FastAPI(title="MPXV Genomics API", lifespan=lifespan)
app.add_middleware(CORSMiddleware,allow_origins=["*"],
                   allow_credentials=True,allow_methods=["*"],
                   allow_headers=["*"])

class SignupRequest(BaseModel):
    username: str
    email:    str
    password: str
    role:     Optional[str] = "viewer"

class UpdateRoleRequest(BaseModel):
    username: str
    role:     str

@app.get("/health")
def health():
    return {"status":"ready" if state["ready"] else "loading",
            "model":state["model"] is not None,
            "device":str(DEVICE)}

@app.post("/auth/signup")
def signup(req: SignupRequest):
    allowed = ["viewer","researcher"]
    role    = req.role if req.role in allowed else "viewer"
    hashed  = hash_password(req.password)
    try:
        with engine.connect() as conn:
            conn.execute(text("""
                INSERT INTO users (username,email,password_hash,role)
                VALUES (:u,:e,:p,:r)
            """),{"u":req.username,"e":req.email,"p":hashed,"r":role})
            conn.commit()
        return {"message":f"Account created with role: {role}"}
    except Exception:
        raise HTTPException(status_code=400,
                            detail="Username or email already exists")

@app.post("/auth/login")
def login(form: OAuth2PasswordRequestForm = Depends()):
    with engine.connect() as conn:
        row = conn.execute(text("""
            SELECT id,password_hash,role FROM users WHERE username=:u
        """),{"u":form.username}).fetchone()
    if not row or not verify_password(form.password,row[1]):
        raise HTTPException(status_code=401,
                            detail="Invalid username or password")
    token = create_token({"sub":form.username,"id":row[0],"role":row[2]})
    return {"access_token":token,"token_type":"bearer",
            "username":form.username,"role":row[2]}

@app.get("/auth/me")
def get_me(user=Depends(get_current_user)):
    return user

@app.post("/analyse")
async def analyse(file: UploadFile=File(...),
                  user=Depends(require_permission("upload"))):
    if not state["ready"]:
        raise HTTPException(status_code=503,detail="Server loading")
    content              = await file.read()
    sample_name, raw_seq = parse_fasta(content.decode("utf-8"))
    if len(raw_seq) < 100:
        raise HTTPException(status_code=400,detail="Sequence too short")
    pred_clade, confidence = predict_clade(raw_seq)
    original    = re.sub(r"\s+","",raw_seq.upper().strip())
    mutations   = detect_mutations(original)
    definite    = [m for m in mutations
                   if m["type"] in ("transition","transversion","definite")]
    candidates  = [m for m in mutations if m["type"]=="candidate"]
    ti_count    = sum(1 for m in mutations if m["type"]=="transition")
    tv_count    = sum(1 for m in mutations if m["type"]=="transversion")
    titv_ratio  = round(ti_count/tv_count,3) if tv_count>0 else None
    clade_check = check_clade_muts(mutations,pred_clade)
    with engine.connect() as conn:
        conn.execute(text("""
            INSERT INTO submissions (
                user_id,sample_name,original_sequence,
                predicted_clade,confidence,
                total_mutations,transitions,transversions,
                titv_ratio,candidate_sites,mutation_list,clade_defining)
            VALUES (:uid,:sn,:seq,:pc,:cf,:tm,:ti,:tv,:tr,:cs,:ml,:cd)
        """),{"uid":user["id"],"sn":sample_name,"seq":raw_seq[:10000],
              "pc":pred_clade,"cf":confidence,"tm":len(definite),
              "ti":ti_count,"tv":tv_count,"tr":titv_ratio,
              "cs":len(candidates),
              "ml":json.dumps([m["notation"] for m in definite[:100]]),
              "cd":json.dumps(clade_check)})
        conn.commit()
    return {"sample_name":sample_name,"sequence_length":len(raw_seq),
            "sequence_preview":raw_seq[:200],"predicted_clade":pred_clade,
            "confidence":confidence,"total_mutations":len(definite),
            "transitions":ti_count,"transversions":tv_count,
            "titv_ratio":titv_ratio,"candidate_sites":len(candidates),
            "mutations":definite[:50],"clade_check":clade_check}

@app.get("/history")
def get_history(user=Depends(require_permission("view_own"))):
    with engine.connect() as conn:
        rows = conn.execute(text("""
            SELECT id,sample_name,predicted_clade,confidence,
                   total_mutations,submitted_at
            FROM submissions WHERE user_id=:uid
            ORDER BY submitted_at DESC LIMIT 20
        """),{"uid":user["id"]}).fetchall()
    return [{"id":r[0],"sample_name":r[1],"predicted_clade":r[2],
             "confidence":r[3],"total_mutations":r[4],
             "submitted_at":str(r[5])} for r in rows]

@app.get("/results/all")
def get_all_results(user=Depends(require_permission("view_all"))):
    with engine.connect() as conn:
        rows = conn.execute(text("""
            SELECT s.id,s.sample_name,s.predicted_clade,s.confidence,
                   s.total_mutations,s.submitted_at,u.username
            FROM submissions s JOIN users u ON s.user_id=u.id
            ORDER BY s.submitted_at DESC LIMIT 100
        """)).fetchall()
    return [{"id":r[0],"sample_name":r[1],"predicted_clade":r[2],
             "confidence":r[3],"total_mutations":r[4],
             "submitted_at":str(r[5]),"uploaded_by":r[6]} for r in rows]

@app.delete("/submissions/{submission_id}")
def delete_submission(submission_id:int,
                      user=Depends(require_permission("delete"))):
    with engine.connect() as conn:
        result = conn.execute(text(
            "DELETE FROM submissions WHERE id=:id"),{"id":submission_id})
        conn.commit()
        if result.rowcount==0:
            raise HTTPException(status_code=404,detail="Not found")
    return {"message":f"Submission {submission_id} deleted"}

@app.get("/admin/users")
def get_all_users(user=Depends(require_permission("manage_users"))):
    with engine.connect() as conn:
        rows = conn.execute(text("""
            SELECT id,username,email,role,created_at
            FROM users ORDER BY created_at DESC
        """)).fetchall()
    return [{"id":r[0],"username":r[1],"email":r[2],
             "role":r[3],"created_at":str(r[4])} for r in rows]

@app.put("/admin/role")
def update_role(req:UpdateRoleRequest,
                user=Depends(require_permission("manage_users"))):
    allowed = ["admin","researcher","viewer"]
    if req.role not in allowed:
        raise HTTPException(status_code=400,
                            detail=f"Role must be one of {allowed}")
    with engine.connect() as conn:
        result = conn.execute(text(
            "UPDATE users SET role=:r WHERE username=:u"),
            {"r":req.role,"u":req.username})
        conn.commit()
        if result.rowcount==0:
            raise HTTPException(status_code=404,detail="User not found")
    return {"message":f"{req.username} updated to {req.role}"}

@app.delete("/admin/users/{username}")
def delete_user(username:str,
                user=Depends(require_permission("manage_users"))):
    if username==user["username"]:
        raise HTTPException(status_code=400,
                            detail="Cannot delete your own account")
    with engine.connect() as conn:
        conn.execute(text(
            "DELETE FROM submissions WHERE user_id="
            "(SELECT id FROM users WHERE username=:u)"),{"u":username})
        result = conn.execute(text(
            "DELETE FROM users WHERE username=:u"),{"u":username})
        conn.commit()
        if result.rowcount==0:
            raise HTTPException(status_code=404,detail="User not found")
    return {"message":f"User {username} deleted"}
