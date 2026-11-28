import os
import requests

url = 'https://pasteur.epa.gov/uploads/10.23719/1524311/USEEIOv2.0.1-411.xlsx'
path = 'work/USEEIOv2.0.1-411.xlsx'
size = int(requests.head(url).headers['Content-Length'])
start = os.path.getsize(path)
chunk = 4 * 1024 * 1024
with open(path, 'ab') as f:
    while start < size:
        end = min(start + chunk - 1, size - 1)
        response = requests.get(url, headers={'Range': f'bytes={start}-{end}'})
        if response.status_code != 206 or len(response.content) != end - start + 1:
            raise RuntimeError((start, response.status_code, len(response.content)))
        f.write(response.content)
        f.flush()
        start = end + 1
        print(start, flush=True)
