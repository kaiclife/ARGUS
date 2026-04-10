import time
import json
import io
import requests
from PIL import Image


def read_jsonline(path, decode=True, verbose=False):
    start = time.time()
    data = []
    with open(path, 'r', encoding='utf-8') as file:
        for line in file:
            if decode:
                data.append(json.loads(line))
            else:
                data.append(line)

    if verbose:
        print("Read file time:", time.time() - start)   
    return data


def write_jsonline(path, data):
    with open(path, 'w') as file:
        for d in data:
            file.write(json.dumps(d, ensure_ascii=False) + '\n')


def fetch_image(url, card_id=None, verbose=True):
    try:
        response = requests.get(url)
        response.raise_for_status()
        if response.status_code == 200:
            image_data = response.content
            return image_data
        else:
            if verbose:
                print(f"无法为{card_id}获取图像{url}，状态码:", response.status_code)
            return None
    except Exception as e:
        if verbose:
            print("获取图像时发生错误:", e)
        return None


def fetch_image_pil(url, card_id=None):
    image_data = fetch_image(url, card_id)
    image = Image.open(io.BytesIO(image_data))
    return image