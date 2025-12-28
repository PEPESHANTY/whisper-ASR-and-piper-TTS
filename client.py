# # save_json.py
# import requests, json, sys
# API = "http://127.0.0.1:7860"
# with open("english_sample.wav","rb") as f:
#     r = requests.post(f"{API}/transcribe",
#     files={"file":("english_sample.wav",f,"audio/wav")},
#     data={"task":"transcribe","return_timestamps":"true"},
#     timeout=None)
# j = r.json()
# open("resp.json","w",encoding="utf-8").write(json.dumps(j, ensure_ascii=False, indent=2))
# open("resp.txt","w",encoding="utf-8").write(j.get("text",""))
# print("Wrote resp.json and resp.txt")


# client.py on your laptop
import requests

API = "http://127.0.0.1:9000"  # because of the tunnel
with open("english_sample.wav", "rb") as f:
    r = requests.post(
        f"{API}/transcribe",
        files={"file": ("english_sample.wav", f, "audio/wav")},
        data={"task": "transcribe", "return_timestamps": "true"},
        timeout=None,
    )
print(r.json()["text"])
