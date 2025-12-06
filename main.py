from pymilvus import MilvusClient, DataType
from pymilvus.bulk_writer import LocalBulkWriter, RemoteBulkWriter, BulkFileType
import random, string, json
import numpy as np

class MilvusBulkWriterExample:
    """
    Milvus BulkWriter 示例类，演示如何生成 Schema、创建 Writer 以及写入模拟数据。
    """
    
    def __init__(self, dim=512):
        self.dim = dim
        self.schema = self.create_schema()

    def call_bulk_import(self, url, collection_name, files):
        """
        调用 Milvus 接口进行 Bulk Import。

        Args:
            url (str): Milvus 服务地址 (e.g., "http://127.0.0.1:19530")
            collection_name (str): 目标集合名称
            files (list): 文件路径列表

        Returns:
            str: 导入任务的 Job ID
        """
        from pymilvus.bulk_writer import bulk_import
        resp = bulk_import(
            url=url,
            collection_name=collection_name,
            files=files,
        )
        job_id = resp.json()['data']['jobId']
        print(f"Bulk import job started. Job ID: {job_id}")
        return job_id

    def get_import_progress(self, url, job_id):
        """
        获取 Bulk Import 任务进度。

        Args:
            url (str): Milvus 服务地址
            job_id (str): 任务 ID
        """
        from pymilvus.bulk_writer import get_import_progress
        resp = get_import_progress(
            url=url,
            job_id=job_id,
        )
        print(json.dumps(resp.json(), indent=4))
        return resp.json()

    def list_import_jobs(self, url, collection_name):
        """
        列出指定集合的 Bulk Import 任务。

        Args:
            url (str): Milvus 服务地址
            collection_name (str): 目标集合名称
        """
        from pymilvus.bulk_writer import list_import_jobs
        resp = list_import_jobs(
            url=url,
            collection_name=collection_name,
        )
        print(json.dumps(resp.json(), indent=4))

    def wait_for_import(self, url, job_id):
        """
        轮询等待 Import 任务完成。
        
        Args:
            url (str): Milvus 服务地址
            job_id (str): 任务 ID
        """
        from pymilvus.bulk_writer import get_import_progress
        import time
        
        print(f"Waiting for import job {job_id} to complete...")
        while True:
            resp = get_import_progress(
                url=url,
                job_id=job_id,
            )
            state = resp.json()['data']['state']
            progress = resp.json()['data']['progress']
            print(f"Job state: {state}, Progress: {progress}%")
            
            if state == "Completed":
                print("Import completed successfully! 🎉")
                break
            elif state == "Failed":
                print("Import failed! ❌")
                break
                
            time.sleep(2)

    def create_index(self, collection_name, url="http://127.0.0.1:19530"):
        """
        为集合创建索引 (加载前必须先创建索引)。
        
        Args:
            collection_name (str): 集合名称
            url (str): Milvus 服务地址
        """
        from pymilvus import MilvusClient
        client = MilvusClient(uri=url)
        
        # 为 float_vector 创建索引
        index_params = client.prepare_index_params()
        
        index_params.add_index(
            field_name="float_vector",
            index_type="IVF_FLAT",
            metric_type="L2",
            params={"nlist": 128}
        )
        
        # 为 binary_vector 创建索引
        index_params.add_index(
            field_name="binary_vector",
            index_type="BIN_IVF_FLAT",
            metric_type="HAMMING",
            params={"nlist": 128}
        )
        
        # 为 float16_vector 创建索引
        index_params.add_index(
            field_name="float16_vector",
            index_type="IVF_FLAT",
            metric_type="L2",
            params={"nlist": 128}
        )

        # 为 sparse_vector 创建索引
        index_params.add_index(
            field_name="sparse_vector",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
            params={"drop_ratio_build": 0.2}
        )
        
        client.create_index(
            collection_name=collection_name,
            index_params=index_params
        )
        print(f"Indexes created for collection '{collection_name}'. ⚡")

    def load_collection(self, collection_name, url="http://127.0.0.1:19530"):
        """
        加载集合到内存，使其可被查询。
        
        Args:
            collection_name (str): 集合名称
            url (str): Milvus 服务地址
        """
        from pymilvus import MilvusClient
        client = MilvusClient(uri=url)
        client.load_collection(collection_name)
        print(f"Collection '{collection_name}' loaded into memory! 🚀")

    def create_schema(self):
        """
        创建 Milvus 集合的 Schema 定义。
        
        Returns:
            CollectionSchema: 定义好的集合结构对象。
        """
        schema = MilvusClient.create_schema(
            auto_id=False,
            enable_dynamic_field=True
        )

        schema.add_field(field_name="id", datatype=DataType.INT64, is_primary=True)
        schema.add_field(field_name="bool", datatype=DataType.BOOL)
        schema.add_field(field_name="int8", datatype=DataType.INT8)
        schema.add_field(field_name="int16", datatype=DataType.INT16)
        schema.add_field(field_name="int32", datatype=DataType.INT32)
        schema.add_field(field_name="int64", datatype=DataType.INT64)
        schema.add_field(field_name="float", datatype=DataType.FLOAT)
        schema.add_field(field_name="double", datatype=DataType.DOUBLE)
        schema.add_field(field_name="varchar", datatype=DataType.VARCHAR, max_length=512)
        schema.add_field(field_name="json", datatype=DataType.JSON)
        schema.add_field(field_name="array_str", datatype=DataType.ARRAY, max_capacity=100, element_type=DataType.VARCHAR, max_length=128)
        schema.add_field(field_name="array_int", datatype=DataType.ARRAY, max_capacity=100, element_type=DataType.INT64)
        schema.add_field(field_name="float_vector", datatype=DataType.FLOAT_VECTOR, dim=self.dim)
        schema.add_field(field_name="binary_vector", datatype=DataType.BINARY_VECTOR, dim=self.dim)
        schema.add_field(field_name="float16_vector", datatype=DataType.FLOAT16_VECTOR, dim=self.dim)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

        schema.verify()
        print(schema)
        return schema

    def create_collection(self, collection_name, url="http://127.0.0.1:19530"):
        """
        根据 Schema 创建 Milvus 集合。
        
        Args:
            collection_name (str): 集合名称。
            url (str): Milvus 服务地址。
        """
        client = MilvusClient(uri=url)
        if client.has_collection(collection_name):
            client.drop_collection(collection_name)
        
        client.create_collection(
            collection_name=collection_name,
            schema=self.schema,
        )
        print(f"Collection '{collection_name}' created.")

    def create_local_writer(self):
        """
        创建一个本地批量写入器。
        
        Returns:
            LocalBulkWriter: 配置好的本地写入器实例。
        """
        writer = LocalBulkWriter(
            schema=self.schema,
            local_path='.',
            segment_size=512 * 1024 * 1024, # Default value
            file_type=BulkFileType.PARQUET
        )
        print("Local bulk writer created.")
        return writer

    def create_remote_writer(self):
        """
        创建一个远程批量写入器，用于上传到 MinIO/S3。
        
        Returns:
            RemoteBulkWriter: 配置好的远程写入器实例。
        """
        ACCESS_KEY="minioadmin"
        SECRET_KEY="minioadmin"
        BUCKET_NAME="a-bucket"

        conn = RemoteBulkWriter.S3ConnectParam(
            endpoint="localhost:9000", # the default MinIO service started along with Milvus
            access_key=ACCESS_KEY,
            secret_key=SECRET_KEY,
            bucket_name=BUCKET_NAME,
            secure=False
        )

        writer = RemoteBulkWriter(
            schema=self.schema,
            remote_path="/",
            connect_param=conn,
            file_type=BulkFileType.PARQUET
        )
        print('Remote bulk writer created.')
        return writer

    def _generate_random_str(self, length=5):
        letters = string.ascii_uppercase
        digits = string.digits
        return ''.join(random.choices(letters + digits, k=length))

    def _gen_binary_vector(self, to_numpy_arr):
        raw_vector = [random.randint(0, 1) for i in range(self.dim)]
        if to_numpy_arr:
            return np.packbits(raw_vector, axis=-1)
        return raw_vector

    def _gen_float_vector(self, to_numpy_arr):
        raw_vector = [random.random() for _ in range(self.dim)]
        if to_numpy_arr:
            return np.array(raw_vector, dtype="float32")
        return raw_vector

    def _gen_fp16_vector(self, to_numpy_arr):
        raw_vector = [random.random() for _ in range(self.dim)]
        if to_numpy_arr:
            return np.array(raw_vector, dtype=np.float16)
        return raw_vector

    def _gen_sparse_vector(self, pair_dict: bool):
        raw_vector = {}
        dim = random.randint(2, 20)
        if pair_dict:
            raw_vector["indices"] = [i for i in range(dim)]
            raw_vector["values"] = [random.random() for _ in range(dim)]
        else:
            for i in range(dim):
                raw_vector[i] = random.random()
        return raw_vector

    def generate_data(self, writer, row_count=10000):
        """
        生成模拟数据并写入到 BulkWriter 中。
        
        Args:
            writer (BulkWriter): 已经初始化的 BulkWriter 实例。
            row_count (int): 要生成的行数。

        Returns:
            list: 生成的文件路径列表。
        """
        for i in range(row_count):
            writer.append_row({
                "id": np.int64(i),
                "bool": True if i % 3 == 0 else False,
                "int8": np.int8(i%128),
                "int16": np.int16(i%1000),
                "int32": np.int32(i%100000),
                "int64": np.int64(i),
                "float": np.float32(i/3),
                "double": np.float64(i/7),
                "varchar": f"varchar_{i}",
                "json": json.dumps({"dummy": i, "ok": f"name_{i}"}),
                "array_str": np.array([f"str_{k}" for k in range(5)], np.dtype("str")),
                "array_int": np.array([k for k in range(10)], np.dtype("int64")),
                "float_vector": self._gen_float_vector(True),
                "binary_vector": self._gen_binary_vector(True),
                "float16_vector": self._gen_fp16_vector(True),
                # "bfloat16_vector": gen_bf16_vector(True),
                "sparse_vector": self._gen_sparse_vector(True),
                f"dynamic_{i}": i,
            })
            if (i+1)%1000 == 0:
                writer.commit()
                print(f'committed {i+1} rows')

        print(f"Generated files: {writer.batch_files}")
        return writer.batch_files


if __name__ == "__main__":
    # 实例化示例类
    example = MilvusBulkWriterExample(dim=512)
    
    # 创建 Writer (可以选择 Local 或 Remote)
    # writer = example.create_local_writer()
    writer = example.create_remote_writer()
    
    # 生成并写入数据
    files = example.generate_data(writer, row_count=10000)

    # 0. 创建集合 (必须先有集合才能导入)
    example.create_collection("quick_setup")
    
    # 示例：调用 Bulk Import (自动使用生成的文件路径)
    job_id = example.call_bulk_import("http://127.0.0.1:19530", "quick_setup", files)
    
    # 示例：查询进度
    # example.get_import_progress("http://127.0.0.1:19530", job_id)
    
    # 阻塞等待导入完成
    example.wait_for_import("http://127.0.0.1:19530", job_id)
    
    # 创建索引 (加载前必须有索引)
    example.create_index("quick_setup")

    # 加载集合 (只有加载后才能查到数据)
    example.load_collection("quick_setup")

    # 示例：列出任务
    example.list_import_jobs("http://127.0.0.1:19530", "quick_setup")
