# 语料管线（MINIMO / 本地中文小模型）

[English](CORPUS_PIPELINE.en.md) | **中文**

## 目标

为 287M 中文对话小模型构建可审计的中英混合预训练语料 + SFT 语料。原则：

1. **来源可登记、授权可审计**：每条来源独立记录 可信度 / 训练价值 / 授权状态
2. **授权是硬闸门**：`pending_rights`（版权待定）数据单独隔离，不混入主训练；模型卡披露不替代授权
3. **可复现**：每个 token bin 附 MANIFEST（来源文件、URL、许可、tokens、train/val 划分）
4. **去重与防污染**：与验证集做 32-token shingle + 短文档精确哈希过滤

## 分层配比（实验性）

| 层 | 目标占比 | 来源举例 |
|---|---:|---|
| 科学、常识与知识 | ~30% | 中文科普（FineWeb-Edu-zh 类清洗数据）、FineWeb-Edu 英文 |
| 真实对话与生活交流 | ~20% | LCCC（清华 CoAI）、ShareGPT 类、医疗 QA、公开对话数据 |
| 现代文学与小说 | ~20% | Project Gutenberg 公版文学；版权待定网络小说隔离 |
| 历史、法律、哲学与人文 | ~10% | 美国宪法/权利法案/独立宣言/联邦党人文集、世界人权宣言等公版文献；OpenStax 美国政府/政治学/哲学/历史教材；维基条目 |
| 数学、逻辑与因果推理 | ~5% | GSM8K、ARC、OpenScience、MetaMathQA、NuminaMath、Orca-Math + 合成基础算术 |
| 其他通用文本 | ~15% | 维基百科、新闻（CC-News / CNN-DailyMail）、AI/科技时事、人工智能条目 |

语言：中文为主体（目标 85%+），英文用于国外历史/法律/人文/数学等素材（受可用公版来源限制，实际英文占比可能升到 ~35%）。

## SFT 数据治理（重要的失败教训）

- 在本项目抽取并统计的特定公开 SFT 数据集样本中（MiniMind 428k 的抽样、以及本项目导出的 GPT 对话会话子集）：**约 97%+ 样本的回答 >256 token，平均 440–620 token，73–99% 含 Markdown/列表**（仅代表这些数据集的抽样统计，不外推到所有公开 SFT 数据）
- 后果：模型学会“作为 AI，以下是几点建议：1. **…**”式长清单，遇到“只回答字母/一句话”的题 exact 正确率为 0
- 修正方向：按**样本数**做回答长度配比（例如 1–32 token 40% / 33–128 35% / 129–256 20% / >256 5%），加入短答日常对话、格式约束题（如 smoltalk 中文 `format-constrain`/`rewrite`/`summary`）、少量合成短问答（需记录合成比例）
- 训练数据需要检查：角色标记、监督掩码（只监督 assistant 正文+EOS）、>128 长度样本截断方向（保留问题而非尾部）

## 对标的数据集/工作

- **FineWeb / FineWeb-Edu**（HuggingFace）：网页语料清洗、教育质量分级 → 我们的科普/百科桶借鉴其“质量过滤后再训练”的思路
- **SmolLM / SmolLM2 / smoltalk**（HuggingFace）：小模型多 token + 合成对话/指令 SFT（含 ~2k 条简单日常对话） → 我们用其 `smoltalk` 与 `smoltalk-chinese` 作为 SFT 补充
- **MiniMind**（jingyaogong）：低成本从零训练链路与 SFT 数据集 → 工程参考之一；实测其 64M 聊天版也存在胡言/复读，说明数据与评测策略不能照搬
- **LCCC**（清华大学 CoAI）：中文日常对话语料 → 用于真实对话桶
- **OpenStax**（Rice University，CC-BY）：教材 → 公民/历史/科学教育
- **Project Gutenberg**：公版经典
- **CC-News / CNN-DailyMail / enwiki**：通用新闻与百科
