# yomitoku-fastapi-server

```
❯ curl -s -X POST "http://localhost:3200/analyze" -F "file=@test.png" | jq .
{
  "format": "json",
  "content": [
    {
      "paragraphs": [],
      "tables": [],
      "words": [
        {
          "points": [
            [
              25,
              10
            ],
            [
              192,
              11
            ],
            [
              192,
              48
            ],
            [
              25,
              46
            ]
          ],
          "content": "こんにちは",
          "direction": "horizontal",
          "rec_score": 0.9998458623886108,
          "det_score": 0.533501267200713
        }
      ],
      "figures": [
        {
          "box": [
            15,
            12,
            191,
            48
          ],
          "order": 0,
          "paragraphs": [
            {
              "box": [
                18,
                12,
                189,
                48
              ],
              "contents": "こんにちは",
              "direction": "horizontal",
              "order": 0,
              "role": null
            }
          ],
          "direction": "horizontal"
        }
      ]
    }
  ]
}
```

fastapiで実装した[日本語に特化した AI 文章画像解析エンジンYomiToku](https://github.com/kotaro-kinoshita/yomitoku)のAPIサーバー
