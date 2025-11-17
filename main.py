from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import os
import sys
import pandas as pd
import asyncio
import concurrent.futures

from typing import Sequence, List

import Inference as bert
import knn_pipeline as knn

ANIME_LIB_CSV = "./anime_titles_full.csv"
KNN_DATA_CSV = "anilist_anime_data_complete.csv"
KNN_TOP_K = 300

bertModel = None
knnModel = None
animeLib = None

THREAD_POOL_SIZE = int(os.getenv("THREAD_POOL_SIZE", "8"))
executor = concurrent.futures.ThreadPoolExecutor(max_workers=THREAD_POOL_SIZE)

print("System Init...")

try:
    animeLib = pd.read_csv(ANIME_LIB_CSV)
    print(f"Loaded anime lib: {len(animeLib)} rows")
except Exception as e:
    animeLib = None
    print(f"Warning: failed to load {ANIME_LIB_CSV}: {e}", file=sys.stderr)


try:
    print("Initializing KNN pipeline...")
    knnModel = knn.build_pipeline(KNN_DATA_CSV, top_k=KNN_TOP_K)
    print("KNN loaded.")
except Exception as e:
    print("Failed to initialize KNN pipeline:", e, file=sys.stderr)
    knnModel = None
    

try:
    print("Initializing BERT...")
    bertModel = bert.init_rec_system()
    if bertModel is None:
        raise RuntimeError("bert.init_rec_system() returned None")
    print("BERT loaded.")
except Exception as e:
    print("Failed to initialize BERT:", e, file=sys.stderr)

app = FastAPI(title="AnimeRecSys - Model: Hoshino Ai v1.2")

ALLOWED_ORIGINS = [
    "*" 
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,     # или ["*"] для разработки
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS", "PUT", "DELETE"],  # или ["*"]
    allow_headers=["*"],               # допустимые заголовки (Content-Type, Authorization и т.д.)
)


class recsRequest(BaseModel):
    animeLibId: int
    top_k: int = 20

class recsResponse(BaseModel):
    recs: List[str]

def getRecsFromBert (animeId: int, num_recs: int):
    mask = animeLib.animelib_id == animeId
    result = animeLib[mask]

    favoriteNames = []
    favoriteIDs = []

    if(result.empty):
        print("BERT error: None in animeLib")
        return -1
    else:
        name = result.romaji_title.item()
        #print(name)
        recSysSearch = bertModel.find_closest_anime(name)
        if recSysSearch:
            anime_id, anime_name = recSysSearch
            favoriteIDs.append(anime_id)
            favoriteNames.append(anime_name)
        else:
            print("BERT error: No anime found in BERT")
            return -2
        
        filters = bert.get_filters()
        num_recommendations = num_recs

        recommendations, scores, message = bertModel.get_recommendations(
                favoriteIDs,
                num_recommendations=num_recommendations,
                filters=filters
            )
        
        recsList = []

        for i, anime in enumerate(recommendations, 1):
            recsList.append(anime["name"])

        #print("BERT recs:", recsList)
        return recsList

def getRecsFromKNN(animeId: int, top_k: int):
    mask = animeLib.animelib_id == animeId
    result = animeLib[mask]

    if(result.empty):
        print("KNN error: None in animeLib")
        return -1
    else:
        if (result.english_title.isna().any()):
            print("KNN error: No english name, skip KNN recs")
            return -3
        else:
            name = result.english_title.item()
            recsList = knnModel.recommend(name, top_k=top_k, alpha=0.1, beta=0)["title_english"].tolist()
            #print("KNN recs:", recsList)
            return recsList
        
def _assign_weights(values: Sequence[str]) -> dict[str, int]:
    weighted: dict[str, int] = {}
    for idx, value in enumerate(values):
        base_weight = 100 - idx * 2
        weight = max(base_weight, 40)
        if isinstance(value, str) and value.strip():
            item = value.strip()
            weighted[item] = max(weighted.get(item, 0), weight)
    return weighted

def merge_weighted_lists(first: Sequence[str], second: Sequence[str], *, top_k: int = 10) -> list[str]:
    weights = _assign_weights(first)
    for item, weight in _assign_weights(second).items():
        weights[item] = weights.get(item, 0) + weight
    if top_k <= 0 or not weights:
        return []

    # Замените key=_weight_key на key=lambda x: x[0]
    return [item for _, item in sorted(((w, i) for i, w in weights.items()), key=lambda x: x[0], reverse=True)[:top_k]]

async def complexRecsBySingleAnime(animeId: int, top_k: int):
    loop = asyncio.get_running_loop()
    tasks = []

    tasks.append(loop.run_in_executor(executor, getRecsFromBert, animeId, top_k))
    tasks.append(loop.run_in_executor(executor, getRecsFromKNN, animeId, top_k))

    bert_result = None
    knn_result = None

    knn_flag = True

    try:
        if tasks:
            completed = await asyncio.gather(*tasks, return_exceptions=True)
            idx = 0
            res = completed[idx]
            idx += 1
            if (res == -1):
                return -1
            elif (res == -2):
                return -12
            else:
                bert_result = res

            res = completed[idx] if idx < len(completed) else None

            if (res == -1):
                return -1
            elif (res == -3):
                knn_flag = False
            else:
                knn_result = res

            if(knn_flag):
                return merge_weighted_lists(first=bert_result, second=knn_result, top_k=top_k)
            else:
                return bert_result
            
    except Exception as e:
        print("Unknown error")
        return -4


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "knn_loaded": knnModel is not None,
        "bert_loaded": bertModel is not None,
        "anime_rows": len(animeLib) if animeLib is not None else 0,
        "thread_pool_size": THREAD_POOL_SIZE
    }

@app.post("/api/get_recs_by_single_title", response_model=recsResponse)
async def singleAnimeRecs(req: recsRequest):
    res = await complexRecsBySingleAnime(animeId=req.animeLibId, top_k=req.top_k)

    if (res == -1):
        raise HTTPException(status_code=503, detail="Ошибка поиска аниме в базе данных")
    elif (res == -12):
        raise HTTPException(status_code=503, detail="Ошибка поиска аниме моделью BERT")
    elif (res == -4):
        raise HTTPException(status_code=503, detail="Произошла неизвестная ошибка")
    else:
        print(res)
        return {"recs": res}


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

# list1 = getRecsFromBert(1, 20)
# list2 = getRecsFromKNN(1, 20)

# print(merge_weighted_lists(first=list1,second=list2, top_k=20))

#bertModel = bert.init_rec_system()
# knnModel = knn.build_pipeline(
#     "anilist_anime_data_complete.csv",
#     top_k=300
# )

# animeLibData = pd.read_csv("./anime_titles.csv")

# mask = animeLibData.animelib_id == 6921
# result = animeLibData[mask]

# print(result)
# if (result.english_title.isna().any()):
#     print("None eng name")

#bertModel.find_closest_anime("Oshi No Ko")
#bertModel.find_closest_anime("[Oshi No Ko]")
#print(knnModel.recommend("Clannad", 20, alpha=0.1, beta=0))

