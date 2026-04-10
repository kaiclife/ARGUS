import os
import io
import json
import time
import random
import uuid
import requests
import argparse
from multiprocessing import Pool, Manager, Queue, Process, Lock, dummy
from tqdm import tqdm
from PIL import Image
from .clients import OpenAIClient, OpenAILoadBalancedClient


class ProcessorOutput(object):
    def __init__(self, success, output):
        self.success = success
        self.output = output

class Processor(object):
    def __init__(self, args, num_workers=1, force_rewrite=False, shared_map=dict(), **kwargs):
        self.args = args
        self.input = getattr(args, "input", "input.jsonl")
        self.output = getattr(args, "output", "output.jsonl")
        self.num_workers = getattr(args, "num_workers", num_workers)
        self.debug = getattr(args, "debug", False)
        self.dummy = getattr(args, "dummy", False)
        self.shuffle = getattr(args, "shuffle", False)
        self.show_elapsed = getattr(args, "show_elapsed", False)
        self.max_attempts = getattr(args, "max_attempts", 3)
        self.sleep_interval = getattr(args, "sleep_interval", 0)
        self.force_rewrite = getattr(args, "force_rewrite", force_rewrite)
        self.load_balance_strategy = getattr(args, "load_balance_strategy", "balance")  # 或者 "random"
        self.shared_map = None
        self.custom_shared_map = shared_map

        # 处理负载均衡参数
        self.base_urls = getattr(args, "base_urls", None)
        if len(self.base_urls) == 1:
            print("Only one base_url provided, disabling load balancing.")
            self.load_balance_strategy = "random"  # 只有一个 URL 时不使用负载均衡
        per_url_concurrency = getattr(args, "per_url_concurrency", None)
        if per_url_concurrency is not None:
            if isinstance(per_url_concurrency, str):
                if "," in per_url_concurrency:
                    self.per_url_concurrency = [int(x) for x in per_url_concurrency.split(",") if x.strip()]
                else:
                    self.per_url_concurrency = int(per_url_concurrency)
            else:
                self.per_url_concurrency = per_url_concurrency
        else:
            self.per_url_concurrency = None

        self.start_time = time.time()

        if self.dummy == True:
            self.num_workers = 1

    def init_worker(self, m, l):
        global shared_map
        shared_map = m
        global lock
        lock = l

    def get_caller(self, server_urls, server_types, **kwargs):
        """获取客户端，优先使用负载均衡"""
        if self.load_balance_strategy == "balance" and "lb_inflight" in shared_map:
            # print("Using load balancer to get client.")
            # 使用负载均衡客户端
            if 'openai' in server_types:
                return OpenAILoadBalancedClient(shared_map, max_attempts=self.max_attempts, **kwargs), 'openai'
            else:
                raise Exception(f'server_type error for load_balancer: {server_types}')
        else:
            # print("Using random selection to get client.")
            # 原有的随机选择逻辑
            index = random.choice(range(len(server_urls)))
            server_url = server_urls[index]
            server_type = server_types[index]
            if server_type == 'openai':
                return OpenAIClient(server_url, max_attempts=self.max_attempts, **kwargs), server_type
            else:
                raise Exception(f'server_type error: {server_type}')

    def return_output(self, success, output):
        return ProcessorOutput(success, output)

    def process_task_wrapper(self, task):
        attempt = 0
        while True:
            if isinstance(task, str):
                task = json.loads(task)
            if shared_map['existing_results_dict'].get(task['id']) is not None:
                print(f"find existing results for id {task['id']}")
                return shared_map['existing_results_dict'][task['id']]

            data = ProcessorOutput(False, None)
            try:
                data = self.process_task(task)
                assert isinstance(data, ProcessorOutput)
            except Exception as e:
                import traceback
                traceback.print_exc()
            finally:
                if data.success == True:
                    return data.output
                elif attempt >= self.max_attempts:
                    print("ERROR: Max tried count, skip this item.")
                    return None
                else:
                    task_id = task.get('id', task.get('index', 'none'))
                    print(f"WARNMING: [task_id={task_id}] Processor attempt {attempt}/{self.max_attempts} times failed. " \
                          f"Retry after {self.sleep_interval} seconds.")
                    attempt += 1
                    time.sleep(self.sleep_interval)

    def process_task(self, task):
        raise NotImplementedError("This method is not implemented yet.")

    def writer(self, result_queue, file_path):
        if file_path is None:
            print("Writer does not write outputs")
        else:
            with open(file_path, 'w') as f:
                while True:
                    data = result_queue.get()
                    if data == "DONE":
                        break
                    f.write(json.dumps(data, ensure_ascii=False) + '\n')
                    f.flush()

    def __call__(self, tasks):
        # find exists
        if self.output is not None and os.path.exists(self.output) and not self.force_rewrite:
            print(f"Read existing response from file: {self.output}")
            existing_results = self.read_jsonline(self.output)
            print(f"Find {len(existing_results)} existing results")
            existing_results_dict = {r['id']: r for r in existing_results}
        else:
            existing_results_dict = {}

        if self.shuffle:
            random.shuffle(tasks)

        # writer process
        result_queue = Queue()
        writer_process = Process(target=self.writer, args=(result_queue, self.output))
        writer_process.start()

        # work process
        results = []
        with Manager() as manager:
            self.shared_map = manager.dict()
            self.shared_map["args"] = self.args
            self.shared_map["existing_results_dict"] = manager.dict(existing_results_dict)
            for key, value in self.custom_shared_map.items():
                self.shared_map[key] = value
            # 创建负载均衡状态（如果负载均衡策略为 "balance"）
            if self.load_balance_strategy == "balance":
                # 直接在 shared_map 中存储配置和共享状态
                self.shared_map["lb_base_urls"] = self.base_urls
                self.shared_map["lb_inflight"] = manager.list([0] * len(self.base_urls))
                self.shared_map["lb_lock"] = manager.Lock()
                self.shared_map["lb_limits"] = self.per_url_concurrency if isinstance(self.per_url_concurrency, list) else [self.per_url_concurrency] * len(self.base_urls)
                print(f"Load balancer initialized with {len(self.base_urls)} URLs: {self.base_urls}")

            print(f"Start {self.num_workers} workers.")
            if self.dummy:
                print("User dummy mp")
                MPPool = dummy.Pool
            else:
                MPPool = Pool
            with MPPool(self.num_workers, initializer=self.init_worker, initargs=(self.shared_map, manager.Lock())) as pool:
                for result in tqdm(pool.imap_unordered(self.process_task_wrapper, tasks), total=len(tasks)):
                    if result is not None:
                        result_queue.put(result)
                        results.append(result)
        print(f"Final tasks count: {len(results)}")

        result_queue.put("DONE")
        writer_process.join()
        print(f"Finish saving data to {self.output}")

        return results

    @staticmethod
    def get_parser():
        parser = argparse.ArgumentParser()
        parser.add_argument("--num_workers", type=int, default=10)
        parser.add_argument("--debug", action="store_true")
        parser.add_argument("--dummy", action="store_true")
        parser.add_argument("--force_rewrite", action="store_true")
        parser.add_argument("--shuffle", action="store_true")
        parser.add_argument("--show_elapsed", action="store_true")
        parser.add_argument("--max_attempts", type=int, default=3)
        return parser

    @staticmethod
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

    @staticmethod
    def fetch_image_pil(url, card_id=None):
        image_data = Processor.fetch_image(url, card_id)
        image = Image.open(io.BytesIO(image_data))
        return image

    @staticmethod
    def read_jsonline(path, decode=True, check_id=True, verbose=False):
        start = time.time()
        data = []
        with open(path, 'r', encoding='utf-8') as file:
            for line in file:
                if decode:
                    line = json.loads(line)
                    if check_id == True and line.get('id') is None:
                        card_id = line.get("card_id", str(uuid.uuid4()))
                        line['id'] = card_id
                    data.append(line)
                else:
                    data.append(line)

        if verbose:
            print("Read file time:", time.time() - start)   
        return data

    @staticmethod
    def write_jsonline(path, data):
        with open(path, 'w') as file:
            for d in data:
                file.write(json.dumps(d, ensure_ascii=False) + '\n')
    
    @staticmethod
    def read_json(path, check_id=True, verbose=False):
        start = time.time()
        with open(path, 'r', encoding='utf-8') as file:
            data = json.load(file)

        if verbose:
            print("Read file time:", time.time() - start)   
        return data

    @staticmethod
    def write_json(path, data):
        with open(path, 'w') as file:
            json.dump(data, file, ensure_ascii=False, indent=4)

    def tic(self):
        self.start_time = time.time()
        return self.start_time
    
    def toc(self, tag=None):
        end_time = time.time()
        duration = end_time - self.start_time
        self.start_time = end_time
        if tag is not None and self.show_elapsed == True:
            print(f"{tag} elapsed: {duration}")
        return duration

    def log_info_to_file(self, card_info):
        log_path = self.args.output.replace('.json', '.log.json')
        with lock: 
            with open(log_path, 'a') as file:
                file.write(card_info + "\n")
