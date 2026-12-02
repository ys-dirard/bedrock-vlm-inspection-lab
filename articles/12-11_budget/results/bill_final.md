# 11月の確定の請求と記録の突き合わせ（2026-12-02 取得）

- 取得: `aws ce get-cost-and-usage`（us-east-1）、期間 2026-11-01〜2026-12-01（UTC）、MONTHLY、UnblendedCost、RECORD_TYPE × SERVICE でまとめた。1回（0.01 USD）
- 応答の `Estimated` は False（確定）。生の応答は `raw/ce_2026-11_final_recordtype_service.json`（アカウント ID は入っていない）

## Cost Explorer の行（USD）

| 種類 | サービス | 請求 |
| --- | --- | --- |
| Usage | Claude Haiku 4.5 (Amazon Bedrock Edition) | 12.2048 |
| Usage | Amazon Bedrock | 8.5487 |
| Usage | Claude Sonnet 4.6 (Amazon Bedrock Edition) | 7.1441 |
| Usage | Amazon Virtual Private Cloud | 1.0920 |
| Usage | Amazon Bedrock AgentCore | 0.4680 |
| Usage | AWS Cost Explorer | 0.1900 |
| Usage | Amazon Relational Database Service | 0.0602 |
| Usage | Amazon Simple Storage Service | 0.0238 |
| Usage | AWS Step Functions | 0.0072 |
| Usage | そのほか（CloudWatch・Athena・DynamoDB など） | 0.0079 |
| Credit | AmazonCloudWatch | -0.0049 |
| Tax | Tax | 2.9900 |
| **合計** | | **32.7317** |

- Usage の合計 29.7466、Tax 2.99（Usage の約10%）、Credit -0.0049

## 記録との突き合わせ

| 分け方 | USD | 出典・見方 |
| --- | --- | --- |
| 記事の検証の記録（28本。どれも11月に実行） | 25.0259 | 12/25 の記事の `results/all_costs.csv`（各記事の `cost_total.md`、11/30 は Cost Explorer の実績 3.27） |
| LT のエージェント（Haiku 4.5） | 2.47 | 11/20 時点の照合（`cost_by_article.md`）で、11/5 の Haiku 4.5 の分と見ているもの |
| 使っていない公開 IPv4 アドレス（VPC） | 1.0920 | 上の表 |
| Cost Explorer の API | 0.19 | 上の表。照合のための呼び出し |
| RDS のバックアップ | 0.0602 | 上の表。記事とは関係しない（11/30 の `cost_explorer_check.md` で毎日 0.002 USD と確認済み） |
| 結び付けられなかった分 | 0.9036 | 残り（11/20 時点の未確認 0.72 を含む。Credit -0.0049 もここに入る） |
| 税 | 2.99 | 上の表 |
| **合計** | **32.7317** | |

- 記録の分は請求の 76%（25.0259 ÷ 32.7317）。記録の外は 7.7058 USD（24%）
- 請求 ÷ 記録 = 1.31（11/20 時点は 20.37 ÷ 14.09 = 1.45）
- 記録の分だけで月の予算 20 USD の 125%。12月の記事の検証も11月に実行したため
- 12/11 の記事の費用（この取得の 0.01 USD）は12月の分で、上の表には入っていない
