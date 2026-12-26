# 微調前 vs 微調後對照

共同樣本數：100。兩份評測紀錄均列出 test split、greedy (do_sample=False)、max_new_tokens=768、seed=3407，prompt 未核對。
數字由 report.py 直接從預測檔重新計算。

## 總覽

| 指標 | 微調前 | 微調後 |
|---|---|---|
| 合法 JSON 率 | 100.0% | 100.0% |
| total exact match | 75.0% | 90.0% |
| 欄位級 micro P | 0.664 | 0.925 |
| 欄位級 micro R | 0.846 | 0.935 |
| 欄位級 micro F1 | **0.744** | **0.930** |

## 各欄位 F1

| 欄位 | 微調前 | 微調後 | Δ | support |
|---|---|---|---|---|
| subtotal | 0.715 | 0.962 | +0.247 | 65 |
| discount | 0.270 | 0.857 | +0.587 | 6 |
| service | 0.571 | 0.917 | +0.345 | 12 |
| tax | 0.691 | 1.000 | +0.309 | 41 |
| total | 0.769 | 0.932 | +0.163 | 95 |
| items.name | 0.756 | 0.872 | +0.115 | 287 |
| items.count | 0.940 | 0.977 | +0.037 | 237 |
| items.unit_price | 0.316 | 0.912 | +0.596 | 67 |
| items.price | 0.871 | 0.938 | +0.067 | 266 |

## 案例展示（基準最失分、微調後改善最大的樣本）

### test_0080

影像：`data/processed/test/images/test_0080.jpg`

Ground truth：
```json
{
  "items": [
    {
      "name": "Viet Milk Coffee",
      "count": 1,
      "unit_price": null,
      "price": 25000
    },
    {
      "name": "+Ice",
      "count": null,
      "unit_price": null,
      "price": null
    },
    {
      "name": "+M",
      "count": null,
      "unit_price": null,
      "price": null
    }
  ],
  "subtotal": 25000,
  "discount": null,
  "service": null,
  "tax": null,
  "total": 25000
}
```
微調前輸出（sample F1 = 0.125）：
```
{
  "items": [
    {
      "name": "Viet Milk Coffee +Ice +M",
      "count": 1,
      "unit_price": 25.0,
      "price": 25.0
    }
  ],
  "subtotal": 25.0,
  "discount": 0.0,
  "service": 0.0,
  "tax": 0.0,
  "total": 25.0
}
```
微調後輸出（sample F1 = 1.000）：
```
{"items":[{"name":"Viet Milk Coffee","count":1,"unit_price":null,"price":25000},{"name":"+Ice","count":null,"unit_price":null,"price":null},{"name":"+M","count":null,"unit_price":null,"price":null}],"subtotal":25000,"discount":null,"service":null,"tax":null,"total":25000}
```

### test_0064

影像：`data/processed/test/images/test_0064.jpg`

Ground truth：
```json
{
  "items": [
    {
      "name": "SINGLE SCOOP",
      "count": null,
      "unit_price": null,
      "price": 16000
    }
  ],
  "subtotal": null,
  "discount": null,
  "service": null,
  "tax": null,
  "total": 16000
}
```
微調前輸出（sample F1 = 0.222）：
```
{
  "items": [
    {
      "name": "SINGLE SCOOP",
      "count": 1,
      "unit_price": 16.0,
      "price": 16.0
    }
  ],
  "subtotal": 16.0,
  "discount": null,
  "service": null,
  "tax": null,
  "total": 16.0
}
```
微調後輸出（sample F1 = 1.000）：
```
{"items":[{"name":"SINGLE SCOOP","count":null,"unit_price":null,"price":16000}],"subtotal":null,"discount":null,"service":null,"tax":null,"total":16000}
```

### test_0005

影像：`data/processed/test/images/test_0005.jpg`

Ground truth：
```json
{
  "items": [
    {
      "name": "TRAD KY TOAST CARTE",
      "count": null,
      "unit_price": null,
      "price": 28182
    }
  ],
  "subtotal": 28182,
  "discount": null,
  "service": null,
  "tax": 2818,
  "total": 31000
}
```
微調前輸出（sample F1 = 0.167）：
```
{
  "items": [
    {
      "name": "TRAD KY TOAST CARTE",
      "count": 1,
      "unit_price": 28.182,
      "price": 28.182
    }
  ],
  "subtotal": 28.182,
  "discount": null,
  "service": null,
  "tax": 2.818,
  "total": 31.0
}
```
微調後輸出（sample F1 = 0.909）：
```
{"items":[{"name":"TRAD KY TOAST CARTE","count":1,"unit_price":null,"price":28182}],"subtotal":28182,"discount":null,"service":null,"tax":2818,"total":31000}
```

### test_0032

影像：`data/processed/test/images/test_0032.jpg`

Ground truth：
```json
{
  "items": [
    {
      "name": "THAI ICED GREEN TEA",
      "count": 1,
      "unit_price": 24000,
      "price": 24000
    }
  ],
  "subtotal": 24000,
  "discount": null,
  "service": null,
  "tax": null,
  "total": 24000
}
```
微調前輸出（sample F1 = 0.333）：
```
{
  "items": [
    {
      "name": "THAI ICED GREEN TEA",
      "count": 1,
      "unit_price": 24.0,
      "price": 24.0
    }
  ],
  "subtotal": 24.0,
  "discount": null,
  "service": null,
  "tax": null,
  "total": 24.0
}
```
微調後輸出（sample F1 = 1.000）：
```
{"items":[{"name":"THAI ICED GREEN TEA","count":1,"unit_price":24000,"price":24000}],"subtotal":24000,"discount":null,"service":null,"tax":null,"total":24000}
```

### test_0081

影像：`data/processed/test/images/test_0081.jpg`

Ground truth：
```json
{
  "items": [
    {
      "name": "3002-Kyoto Choco Mochi",
      "count": 2,
      "unit_price": 14000,
      "price": 28000
    },
    {
      "name": "1001-Choco Bun",
      "count": 1,
      "unit_price": 22000,
      "price": 22000
    },
    {
      "name": "6001-Plastic Bag Small",
      "count": 1,
      "unit_price": 0,
      "price": 0
    }
  ],
  "subtotal": null,
  "discount": null,
  "service": null,
  "tax": null,
  "total": 50000
}
```
微調前輸出（sample F1 = 0.370）：
```
{
  "items": [
    {
      "name": "Kyoto Choco Mochi",
      "count": 2,
      "unit_price": 14.0,
      "price": 28.0
    },
    {
      "name": "Choco Bun",
      "count": 1,
      "unit_price": 22.0,
      "price": 22.0
    },
    {
      "name": "Plastic Bag Small",
      "count": 1,
      "unit_price": 0.0,
      "price": 0.0
    }
  ],
  "subtotal": 50.0,
  "discount": null,
  "service": null,
  "tax": null,
  "total": 50.0
}
```
微調後輸出（sample F1 = 1.000）：
```
{"items":[{"name":"3002-Kyoto Choco Mochi","count":2,"unit_price":14000,"price":28000},{"name":"1001-Choco Bun","count":1,"unit_price":22000,"price":22000},{"name":"6001-Plastic Bag Small","count":1,"unit_price":0,"price":0}],"subtotal":null,"discount":null,"service":null,"tax":null,"total":50000}
```
