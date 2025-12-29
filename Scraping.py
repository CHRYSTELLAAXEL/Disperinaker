import json
import requests
import csv
import re
import time
from datetime import datetime

#Buat cookies nya dulu, 
# 1. caranya install extension "Cookie Editor" di browser
# 2. login instagram di browser
# 3. buka akun disnaker
# 4. klik icon extension Cookie Editor di browser
# 5. export cookies ke format JSON, simpan sebagai cookies.json di folder yang sama dengan script ini

# === CONFIG ===
COOKIE_FILE = "cookies.json"
POST_URL = "https://www.instagram.com/p/CfIiZbejUI3/"
OUTPUT_CSV = "comments_1.csv"

# === UTIL ===
def load_cookies(path):
    with open(path, "r", encoding="utf-8") as f:
        cookies_json = json.load(f)
    return {cookie["name"]: cookie["value"] for cookie in cookies_json}

def get_shortcode(url):
    match = re.search(r"/(p|reel|tv)/([^/?]+)", url)
    return match.group(2) if match else None

def safe_get(dct, *keys, default=None):
    for key in keys:
        if isinstance(dct, dict) and key in dct:
            dct = dct[key]
        else:
            return default
    return dct

def fetch_replies(shortcode, parent_id, cookies):
    headers = {"User-Agent": "Mozilla/5.0"}
    replies = []
    end_cursor = ""

    while True:
        variables = {
            "comment_id": parent_id,
            "first": 50,
            "after": end_cursor
        }

        url = (
            "https://www.instagram.com/graphql/query/"
            "?query_hash=51fdd02b67508306ad4484ff574a0b62"
            f"&variables={json.dumps(variables)}"
        )

        res = requests.get(url, headers=headers, cookies=cookies)
        if res.status_code != 200:
            print(f"⚠️ Gagal ambil reply untuk {parent_id}: {res.status_code}")
            break

        data = res.json()
        edges = safe_get(data, "data", "comment", "edge_threaded_comments", "edges", default=[])

        for edge in edges:
            node = edge["node"]
            replies.append({
                "comment_id": node["id"],      # <— ID balasan asli Instagram
                "user": node["owner"]["username"],
                "text": node["text"],
                "likes": node["edge_liked_by"]["count"],
                "created_at": datetime.fromtimestamp(node["created_at"]).strftime("%Y-%m-%d %H:%M:%S"),
                "reply_to": parent_id,         # <— ID parent (siapa yang dibalas)
            })

        page_info = safe_get(data, "data", "comment", "edge_threaded_comments", "page_info", default={})
        if not page_info.get("has_next_page"):
            break
        end_cursor = page_info.get("end_cursor")

        time.sleep(0.3)

    return replies

def scrape_comments(shortcode, cookies):
    headers = {"User-Agent": "Mozilla/5.0"}
    comments = []
    end_cursor = ""

    print(f"Scraping komentar dari post: {shortcode}")

    while True:
        variables = {"shortcode": shortcode, "first": 50, "after": end_cursor}
        url = (
            "https://www.instagram.com/graphql/query/"
            "?query_hash=97b41c52301f77ce508f55e66d17620e"
            f"&variables={json.dumps(variables)}"
        )

        res = requests.get(url, headers=headers, cookies=cookies)
        if res.status_code != 200:
            print(f"⚠️ Error {res.status_code}: {res.text[:200]}")
            break

        try:
            data = res.json()
        except json.JSONDecodeError:
            print("⚠️ JSON error")
            break

        edges = safe_get(data, "data", "shortcode_media", "edge_media_to_parent_comment", "edges", default=[])

        for edge in edges:
            node = edge["node"]
            comment = {
                "comment_id": node["id"],   # <— ID komentar asli Instagram
                "user": node["owner"]["username"],
                "text": node["text"],
                "likes": node["edge_liked_by"]["count"],
                "created_at": datetime.fromtimestamp(node["created_at"]).strftime("%Y-%m-%d %H:%M:%S"),
                "reply_to": "0",            # komentar utama = tidak reply
            }

            comments.append(comment)

            replies = fetch_replies(shortcode, node["id"], cookies)
            comments.extend(replies)

        page_info = safe_get(data, "data", "shortcode_media", "edge_media_to_parent_comment", "page_info", default={})
        if not page_info.get("has_next_page"):
            break
        end_cursor = page_info.get("end_cursor")

        time.sleep(0.5)

    print(f"Total komentar: {len(comments)}")
    return comments

def save_to_csv(comments, output_file):
    with open(output_file, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["comment_id", "user", "text", "likes", "created_at", "reply_to"])
        writer.writeheader()
        writer.writerows(comments)
    print(f"Komentar disimpan ke: {output_file}")

# === MAIN ===
if __name__ == "__main__":
    cookies = load_cookies(COOKIE_FILE)
    shortcode = get_shortcode(POST_URL)
    if not shortcode:
        print("Gagal ambil shortcode dari URL.")
        exit()

    comments = scrape_comments(shortcode, cookies)
    if comments:
        save_to_csv(comments, OUTPUT_CSV)