"""Create a small test Excel file under data/raw for quick preprocessing tests."""
import os
import pandas as pd


def create_test_excel(path='data/raw/test_small.xlsx'):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df = pd.DataFrame([
        {
            'schema': 'mysql',
            '表名称': 'ANTIMONEYLAUNDERINGBLACKLIST',
            '表备注': '反洗钱黑名单表',
            '字段备注': '原体字符名称',
            '人工标注标签': '黑名单客户名称',
            '字段类型': 'VARCHAR',
            '字段长度': 100,
        }
    ])
    df.to_excel(path, index=False)
    print('created', path)


if __name__ == '__main__':
    create_test_excel()

