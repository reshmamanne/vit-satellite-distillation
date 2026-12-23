import re
t = open('gpu_log.csv', 'rb').read().replace(b'\x00', b'').decode(errors='ignore')
rows = re.findall(r'(\d+)\s*%\s*,\s*(\d+)\s*MiB', t)
print(len(rows), 'readings found')
if rows:
    u = [int(a) for a, b in rows]
    m = [int(b) for a, b in rows]
    print('peak util %', max(u), '| peak mem MiB', max(m))
