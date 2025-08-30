# yomitoku-fastapi-server

```
curl -XPOST -F "file=@capture.png" "http://localhost:3200/analyze?format=json" | jq .
```

fastapiで実装した[日本語に特化した AI 文章画像解析エンジンYomiToku](https://github.com/kotaro-kinoshita/yomitoku)のAPIサーバー
