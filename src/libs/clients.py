import uuid
import time
import grpc
import json
import base64
import requests
import numpy as np
from PIL import Image
from io import BytesIO
from openai import OpenAI
from multiprocessing import Manager


class BaseClient(object):
    def __init__(self, url, max_attempts=5, sleep_interval=0.5):
        self.url = url
        self.max_attempts = max_attempts
        self.sleep_interval = sleep_interval

    def __call__(self, data, **kwargs):
        attempt = 0
        while True:
            try:
                processed_data = self.process_request(data, **kwargs)
                response = self.call_api(processed_data, **kwargs)
                response = self.process_response(response, **kwargs)
                return response
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f"WARNMING: Client ({self.url}) attempt {attempt}/{self.max_attempts} times failed, " \
                      f"retry after {self.sleep_interval} seconds.")
                if attempt >= self.max_attempts:
                    break
                attempt += 1
                time.sleep(self.sleep_interval)

    def process_request(self, data, **kwargs):
        return data

    def call_api(self, **kwargs):
        raise NotImplementedError("This method is not implemented yet.")

    def process_response(self, response, **kwargs):
        return response


class OpenAIClient(BaseClient):
    """支持单个 URL 的 OpenAI 客户端"""

    def __init__(self, url, **kwargs):
        super().__init__(url=url)
        openai_api_key = "EMPTY"
        openai_api_base = url
        self.client = OpenAI(
            api_key=openai_api_key,
            base_url=openai_api_base,
        )
        self.is_thinking = kwargs.get("is_thinking", False)

    def process_request(self, data, **kwargs):
        if kwargs.get("process_message", False):    # 是否处理为 message 格式
            messages = self.make_message(data, system_prompt=kwargs.get("system_prompt", None))
            return messages
        return data

    def call_api(self, messages, **kwargs):
        temperature = kwargs.get("temperature", 0.7)
        top_p = kwargs.get("top_p", None)
        max_tokens = kwargs.get("max_tokens", None)
        max_completion_tokens = kwargs.get("max_completion_tokens", None)
        response = self.client.chat.completions.create(
            model=self.client.models.list().data[0].id if kwargs.get("model") is None else kwargs.get("model"),
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            max_completion_tokens=max_completion_tokens,
        )
        return response

    def process_response(self, response, **kwargs):
        if self.is_thinking:
            # 分离出thinking部分和回答部分
            response_str = response.choices[0].message.content
            thinking, answer = response_str.split("</think>")
            output = {
                "response_str": response_str,
                "thinking": thinking.strip(),
                "answer": answer.strip(),
                "finish_reason": response.choices[0].finish_reason
            }
            return output
        else:
            answer = response.choices[0].message.content
            output = {"answer": answer, "finish_reason": response.choices[0].finish_reason}
            return output

    @property
    def get_client(self):
        return self.client

    @staticmethod
    def image_base64(image_file):
        if isinstance(image_file, str):
            image = Image.open(image_file).convert("RGB")
            jpeg_buffer = BytesIO()
            image.save(jpeg_buffer, format='JPEG', quality=95)
            jpeg_bytes = jpeg_buffer.getvalue()
            base64_encoded = base64.b64encode(jpeg_bytes).decode('utf-8')
            image_data = f"data:image;base64,{base64_encoded}"
        elif isinstance(image_file, Image.Image):
            jpeg_buffer = BytesIO()
            image_file.save(jpeg_buffer, format='JPEG', quality=95)
            jpeg_bytes = jpeg_buffer.getvalue()
            base64_encoded = base64.b64encode(jpeg_bytes).decode('utf-8')
            image_data = f"data:image;base64,{base64_encoded}"
        elif isinstance(image_file, bytes):
            base64_encoded = base64.b64encode(image_file).decode('utf-8')
            image_data = f"data:image;base64,{base64_encoded}"
        else:
            raise ValueError(f"Unsupported image_file type: {type(image_file)}")
        return image_data

    def make_message(self, content_list, system_prompt=None):
        """
        content_list: [
            {"type": "text", "text": "..."},
            {"type": "image", "image": "image_path"},
            ...
        ]
        """
        def build_content_item(item):
            if item["type"] == "text":
                return {
                    "type": "text",
                    "text": item["text"]
                }
            elif item["type"] == "image":
                image_path = item["image"]
                return {
                    "type": "image_url",
                    "image_url": {
                        "url": OpenAIClient.image_base64(image_path)
                    }
                }
            else:
                raise ValueError(f"Unknown content type: {item['type']}")

        content = [build_content_item(item) for item in content_list]

        if system_prompt:
            return [
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": content
                }
            ]
        else:
            return [
                {
                    "role": "user",
                    "content": content
                }
            ]


class OpenAILoadBalancedClient(OpenAIClient):
    """
    支持多 URL 负载均衡的 OpenAI 客户端
    使用 shared_map 实现跨进程负载均衡
    """

    def __init__(self, shared_map, **kwargs):
        """
        Args:
            shared_map: 共享字典，包含 lb_base_urls, lb_inflight, lb_lock, lb_limits
        """
        # 从 shared_map 获取配置
        self.shared_map = shared_map
        super().__init__(url=shared_map["lb_base_urls"][0], **kwargs)
        self.openai_api_key = "EMPTY"

    def __call__(self, data, **kwargs):
        """调用 API，自动选择负载最小的 URL"""
        url, idx = self._get_url()
        try:
            openai_api_base = url
            self.client = OpenAI(api_key=self.openai_api_key, base_url=openai_api_base)
            # 使用 BaseClient 的 __call__ 处理重试逻辑
            return super().__call__(data, **kwargs)
        finally:
            self._release_url(idx)

    def _get_url(self):
        """获取当前负载最小的 URL"""
        while True:
            with self.shared_map["lb_lock"]:
                min_inflight = None
                candidate = None
                for idx, (count, limit) in enumerate(zip(self.shared_map["lb_inflight"], self.shared_map["lb_limits"])):
                    if count < limit:
                        if min_inflight is None or count < min_inflight:
                            min_inflight = count
                            candidate = idx
                if candidate is not None:
                    self.shared_map["lb_inflight"][candidate] += 1
                    return self.shared_map["lb_base_urls"][candidate], candidate
            time.sleep(0.001)

    def _release_url(self, idx):
        """释放 URL"""
        with self.shared_map["lb_lock"]:
            self.shared_map["lb_inflight"][idx] = max(0, self.shared_map["lb_inflight"][idx] - 1)
