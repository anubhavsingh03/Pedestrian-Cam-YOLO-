import urllib.request

url = "https://pjreddie.com/media/files/yolo.weights"
filename = "yolo.weights"

print(f"Downloading {url}...")
urllib.request.urlretrieve(url, filename)
print("Download complete! You should see yolo.weights in your folder now.")