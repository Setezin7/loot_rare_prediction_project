import urllib.request
import json

url = 'http://127.0.0.1:5000/predict'
payload = {'features': {'player_level': 35, 'avg_damage': 160, 'dungeon_time_min': 45, 'luck': 0.25, 'weapon_type': 'sword'}}
data = json.dumps(payload).encode('utf-8')

req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'}, method='POST')
try:
    with urllib.request.urlopen(req, timeout=5) as resp:
        print('Status:', resp.status)
        print('Response:', resp.read().decode('utf-8'))
except Exception as e:
    print('Error:', type(e).__name__, '-', e)
