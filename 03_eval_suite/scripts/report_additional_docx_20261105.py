#!/usr/bin/env python3
"""Render the audited CSVs as detailed Chinese methods/results and interpretation."""
from pathlib import Path
import csv, hashlib, json
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/additional_analysis_20261105'
TASKS=['cxr_atelectasis','cxr_cardiomegaly','cxr_consolidation','cxr_edema','cxr_lung_opacity','cxr_pleural_effusion','cxr_pneumothorax','cxr_support_devices','ed_critical','ed_return_72h','inp_death','inp_icu_after_24h']
CN=dict(zip(TASKS,['肺不张','心影增大','肺实变','肺水肿','肺部阴影','胸腔积液','气胸','支持装置（support devices）','急诊危重','72 小时再次急诊','住院死亡','24 小时后转入 ICU']))
MODELS=['JEV-1.14','GPT','Gemini','DeepSeek','GLM']
def rows(name):return list(csv.DictReader((OUT/(name+'.csv')).open()))
def num(r,k):return float(r[k])
def pct(x):return f'{100*float(x):.1f}%'
def point(r,k):return f'{float(r[k]):.4f}'
def interval(r,k,scale=100,digits=1):
    return f"{scale*num(r,k):.{digits}f} [{scale*num(r,k+'_lo'):.{digits}f}, {scale*num(r,k+'_hi'):.{digits}f}]"
def table(headers,rs):return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rs])+'\n'
def get(rs,**kw):
    found=[r for r in rs if all(r[k]==v for k,v in kw.items())];assert len(found)==1;return found[0]
a1=rows('A1_cxr_metrics');coverage=rows('A1_field_completeness');contrasts=rows('A1_paired_model_contrasts');a2=rows('A2_variance_decomposition');a3=rows('A3_E2_E3_paired');c3=rows('A3_between_model_paired');joint=rows('A1_reader_joint_semantics');risk=rows('A1_existing_risk_oof')
folds=json.loads((OUT/'fold_assignment_summary.json').read_text())
p=[]
def add(s):p.append(s.strip()+'\n')
add('''# 按 aditional—analyze.docx 完成的补充分析：对象、方法与结果

完成日期：2026-11-05。需求原文：[提取文本](REQUEST_EXTRACTED.txt)。本文件记录分析对象、计算方法和完整结果；对结果的判读、可用于论文的主张及推荐组织方式单独放在 [INTERPRETATION_ZH.md](INTERPRETATION_ZH.md)。

三项分析均已完成，使用现有逐条预测，没有新增模型推理。新增计算包括胸片患者五折 Platt 校准、训练折选择特异度阈值、两因素方差分解及患者配对 bootstrap。没有修改论文正文、主表或已交付的压缩包。

## 1. 数据范围与共同统计规则

- 分析一：五个原生图像模型 × 八个胸片征象；另核对四个 frozen reader 的 14 字段联合输出，并复用四项风险任务已有的七模型 OOF 校准。
- 分析二：四个 reader × 三个下游决策模型，共 12 个组合，覆盖八个征象和四个风险任务；另给出删除历史 JEV-1.13 后的 4×2 对照。
- 分析三：五模型共同 recipient 病例上的 E2/E3 比较，逐任务分析，单独标出 support devices。
- 本轮沿用冻结实验中的模型标识。`JEV` 表示历史 JEV-1.13，`JEV-1.14` 单独列出；`GPT` 等沿用已有结果名，不根据名称推断新的版本。Lingshu、Huatuo 不在这组已有 reader/干预实验中。
- 每项任务均按患者进行 2,000 次有放回聚类抽样，同一患者的所有记录同步入样；同一任务的模型、条件和效应分量共享抽样权重。95% 区间使用百分位法，逐项报告，不作多重比较校正。
- 指标按任务记录计算；聚类抽样解决同一患者多记录的依赖，不改成每患者等权平均。AUROC 的单类别重采样记为未定义，不填值、不重抽；CSV 同时记录有效重复数。
- OOF 指标的 bootstrap 固定已经拟合好的折外概率和阈值，反映评价样本的不确定性；不会在每次 bootstrap 中重新拟合校准器。E2/E3 抽样固定原有 donor 分配。
- 所有阳性、阴性及漏检均相对于现有冻结参考标签。数值差异与机制解释分开陈述，不把区间包含零当作等效检验通过。

### 1.1 各分析实际支持集

分析一为五模型原始 `text_image` 共同有效记录；分析二为 12 组合共同有效记录；分析三沿用冻结的五模型、各干预条件共同支持集。因此三项分析的分母有意不同，分别在各自内部进行配对。缺失输出不作为阴性预测。''')
add(table(['任务','原始选中记录','分析一共同有效','分析一阳性','分析二共同有效','分析三共同有效'],[[CN[t],get(coverage,task=t,model='GPT')['selected'],get(a1,task=t,model='GPT')['n'],get(a1,task=t,model='GPT')['positive'],get(a2,task=t,grid='4x3')['n'],get(a3,task=t,model='GPT')['n']] for t in TASKS[:8]]+[[CN[t],get(a2,task=t,grid='4x3')['selected'],'—','—',get(a2,task=t,grid='4x3')['n'],'—'] for t in TASKS[8:]]))
add(f"分析一共 {sum(int(r['n']) for r in a1 if r['model']=='GPT'):,} 条共同有效胸片任务记录；分析二共 {sum(int(r['n']) for r in a2 if r['grid']=='4x3'):,} 条二分类任务记录；分析三共 {sum(int(r['n']) for r in a3 if r['model']=='GPT'):,} 条共同 recipient 任务记录。数字是任务记录数，不是去重患者数。各任务患者数见 CSV。")
add('''## 2. 分析一：字段完整、阈值漏检与折外校准

### 2.1 分析对象

主分析读取五模型 `text_image` 的冻结有效性和概率特征。每个任务请求一个目标概率字段。另读取四个 frozen reader 的联合输出：每个 case 包含 14 个发现概率。后者按 case 去重，避免同一份 reader 输出因对应多个任务而被重复计数。

这两条输入路径分别分析：主分析的单问题概率不冒充联合报告；联合输出的语义漏检直接用对应 case 的 finding probability 和该任务金标准计算。

### 2.2 计算方法

1. **字段完整率**：有合法答案及完整、有效概率的选中任务数 / 全部选中任务数。联合输出另计算有效数值字段数 / 请求字段数。数字须有限且位于 [0,1]。
2. **原始漏检率**：以 `p≥0.5` 判阳性，`FNR=FN/阳性数=1−sensitivity`。同时报告 specificity，以保留对应的假阳性代价。
3. **训练折特异度至少 90% 的 OOF 决策**：每个测试折只使用其余四折阴性样本的概率选择阈值。排序后取第 `ceil(0.9×训练阴性数)` 个阴性概率的下一个可表示浮点数；按 `p≥阈值` 判阳性。这是保留概率并列关系的确定性阈值规则，保证训练 specificity≥90%。测试折的 specificity 用测试标签独立计算，未强行改为 90%。
4. **OOF Platt**：每任务、每模型分别拟合 `sigmoid(a×logit(p)+b)`。参数与已有风险任务协议一致：C=1、lbfgs、max_iter=2000、tol=1e−10；只为计算有限 logit 将输入截到 [1e−6,1−1e−6]，原始输出不改。折外校准概率仍以 0.5 判阳性。
5. **恢复与新增漏检分开计算**：原始 FN 中经校准成为 TP 的数量、原始 TP 中经校准成为 FN 的数量均保留。净 FN 减少不能代替前者。
6. **配对比较**：JEV-1.14 减其他模型，分别计算原始灵敏度、OOF90 灵敏度、OOF Platt 灵敏度的差值和患者配对区间。

现有四风险 OOF 文件没有胸片校准结果。因此胸片是本轮新做的离线拟合；风险附表直接复用旧 OOF 概率，不重新训练。''')
add(f"五折分配保留原风险任务的 {folds['existing_risk_patients']:,} 名患者映射。胸片全选中集涉及 {folds['cxr_patients']:,} 名患者，其中 {folds['cxr_existing_assignment']:,} 名直接沿用已有折，新增 {folds['new_cxr_patients']} 名按原患者哈希排序规则轮转分入五折，不使用标签。五折胸片患者数为 {', '.join(str(v) for v in folds['cxr_counts_per_fold'].values())}。每个患者跨任务保持同折。全部 200 个胸片 Platt 拟合斜率均为正；因此各折内是单调递增映射，折外合并后不主张所有记录共享同一个全局排序变换。")
add('### 2.3 字段完整率')
add(table(['模型','有效字段任务数 / 选中数','总体完整率','逐任务最低完整率'],[[m,f"{sum(int(r['valid']) for r in coverage if r['model']==m)} / 1897",pct(sum(int(r['valid']) for r in coverage if r['model']==m)/1897),pct(min(num(r,'field_completeness') for r in coverage if r['model']==m))] for m in MODELS]))
add(table(['联合 reader','去重 case 数','每 case 请求字段','有效字段 / 请求字段','14 字段均完整的 case 数'],[[r['reader'],r['unique_cases'],r['requested_per_case'],r['valid_fields']+' / '+r['requested_fields'],r['complete_cases']] for r in rows('A1_reader_joint_completeness')]))
add('联合 reader 的 100% 是最终冻结、进入下游实验的输出完整率。冻结流程本身检查 14 字段齐全且合法；本结果不估计首次生成成功率、重试次数或无约束自然语言报告的完整率。7515 是 case 数，不将其称为去重图像数。')
add('''### 2.4 五模型全部征象结果

百分比均以本任务共同有效支持计算。`OOF90` 表示训练折按 90% 特异度目标选阈值；其后列出测试折实际特异度。为便于阅读，点估计表与区间表分开；完整逐指标区间见 [A1_cxr_metrics.csv](A1_cxr_metrics.csv)。''')
for m in MODELS:
    add('#### '+m)
    add(table(['征象','阳性数','原始 FN','原始灵敏度 / 特异度','OOF90 灵敏度 / 实际特异度','Platt 灵敏度 / 特异度','Platt 恢复 FN / 新增 FN'],[[CN[t],r['positive'],r['raw_fn'],pct(r['raw_sensitivity'])+' / '+pct(r['raw_specificity']),pct(r['oof90_sensitivity'])+' / '+pct(r['oof90_specificity']),pct(r['platt_sensitivity'])+' / '+pct(r['platt_specificity']),r['raw_fn_recovered']+' / '+r['new_fn_after_platt']] for t in TASKS[:8] for r in [get(a1,task=t,model=m)]]))
add('Gemini 的 support devices 在五个训练折中，达到至少 90% 特异度都需要阈值严格高于 1，因为顶端概率并列包含足够多的阴性。因此确定性规则在测试折不判任何阳性，灵敏度 0%、特异度 100%。这不是计算失败，也不是测试时用标签选择阈值；它表明该离散概率分布没有可用的非空确定性决策点达到训练特异度目标。本轮不随机拆分并列分数，也不插值 ROC 操作点。')
add('![原始灵敏度与 OOF90 灵敏度](A1_sensitivity_dumbbell.png)\n\n图中空心点为原始 0.5 阈值，实心点为 OOF90；横线连接同一模型两种操作点，不表示数值必须上升。右侧标注全选中任务上的有效字段率。原始/调整后特异度见上表；[PDF](A1_sensitivity_dumbbell.pdf)。')
add('''### 2.5 JEV-1.14 与 GPT 的配对差值

单位为百分点，数值为 JEV-1.14−GPT；括号为 95% 患者配对区间。表内 OOF90 比较共同训练目标的折外结果，实际测试特异度并非强制完全相等。''')
add(table(['征象','原始灵敏度差','OOF90 灵敏度差','Platt 灵敏度差'],[[CN[t],interval(r,'raw_sensitivity_gap'),interval(r,'oof90_sensitivity_gap'),interval(r,'platt_sensitivity_gap')] for t in TASKS[:8] for r in [get(contrasts,task=t,right='GPT')]]))
add('肺实变的原始差值为 28.4 pp，OOF90 后为 −0.9 pp；肺水肿由 19.1 pp 变为 −0.8 pp，后两者区间均跨零。肺不张的 OOF90 差值为 +11.5 pp [5.0,18.1]。气胸的原始差值为 −23.1 pp，调整后点估计为 +7.7 pp，后者区间下界为 0。全部其他模型的同类比较及差值变化区间见 [A1_paired_model_contrasts.csv](A1_paired_model_contrasts.csv)。')
add('''### 2.6 联合 14 字段输出中的真实语义检查

这里直接取 frozen reader 联合输出中的对应 finding probability，而非主分析的单任务输出。四 reader 每个 case 的 14 个字段均完整；下表仍可见参考标签阳性在 0.5 阈值下被判为阴性。每格为 `FN/阳性数（FNR）`，均使用原始 1897 条任务记录。''')
add(table(['征象','GPT reader','Gemini reader','DeepSeek reader','GLM reader'],[[CN[t]]+[f"{r['fn']}/{r['positive']}（{pct(r['raw_fnr'])}）" for reader in ['gpt','gemini','deepseek','glm'] for r in [get(joint,task=t,reader=reader)]] for t in TASKS[:8]]))
add('完整灵敏度、特异度、AUROC 与患者区间见 [A1_reader_joint_semantics.csv](A1_reader_joint_semantics.csv)。这些数值衡量固定阈值下的发现漏检，不等同于“模型没有观察到该征象”，也不等同于文字字段缺失。')
add('''## 3. 分析二：reader–downstream 双因素方差分解

### 3.1 分析对象与主模型

Reader 为 GPT、Gemini、DeepSeek、GLM；下游为历史 JEV-1.13、JEV-1.14、Microsoft decision-1。12 组合在全部 6663 条二分类任务记录上均有有效概率，不需要不平衡数据填补。

按任务分别拟合平衡固定效应分解，令 i 为记录、r 为 reader、d 为下游：

`p[i,r,d] = α[i] + β[r] + γ[d] + δ[r,d] + ε[i,r,d]`。

先以每条记录在 12 组合的平均概率去中心，吸收病例固定差异；再用跨记录的单元格均值求 reader、downstream 和交互效应。对三者施加均值为零的标准 ANOVA 约束，平衡设计下三项正交。各 reader 和下游配置等权，不按模型类别数量重新加权。

- `SS_reader = N×D×Σ_r β[r]^2`
- `SS_downstream = N×R×Σ_d γ[d]^2`
- `SS_interaction = N×Σ_(r,d) δ[r,d]^2`
- **三项占比**：各 SS 除以三项 SS 之和，即“已解释模块变异”内部的比例。
- **已解释比例**：三项 SS 之和 / 去掉记录固定差异后的全部 SS。未解释部分保留为随病例变化的模块效应，不当作无效数据。
- **概率变化 RMS**：每个组合概率相对该记录平均概率的均方根，保留绝对变化量。

每次患者 bootstrap 都根据重采样记录重算单元格均值及三个 SS，不是只对固定的占比平均。参考标签用于复算各单元格 AUROC，但不进入本方差分解；所以这里分解的是输出概率差异，不是错误率或 AUROC 的贡献。

### 3.2 主分析：跨记录固定效应

三项占比及解释比例均为百分比，附 95% 患者 bootstrap 区间。''')
add(table(['任务','reader 占比','downstream 占比','交互占比','解释全部病例内变异的比例','概率 RMS'],[[CN[t],interval(r,'reader_share'),interval(r,'downstream_share'),interval(r,'interaction_share'),interval(r,'module_explained_fraction'),point(r,'within_record_rms')] for t in TASKS for r in [get(a2,task=t,grid='4x3')]]))
add('主分析中 reader 的点估计占比在 6/8 个征象最大；心影增大、肺实变的 downstream 均值效应占比更高。四项风险的 downstream 占比均最大，为 87.6%–99.2%。主分析的已解释比例在征象任务为 4.1%–27.9%，在风险任务为 32.8%–78.5%。这两种分母不能混用。')
add('![跨记录固定效应分解](A2_variance_decomposition.png)\n\n上面是三项在已解释模块变异中的比例；下面是该固定效应模型解释全部病例内变异的比例。虚线分隔八个征象和四个风险；[PDF](A2_variance_decomposition.pdf)。')
add('''### 3.3 补充：允许 reader/downstream 效应随病例变化

固定均值效应回答“某个 reader 或下游是否在所有病例上整体推高/压低概率”。为了进一步回答“对具体病例，换哪个模块会带来更多变化”，同时计算逐病例正交分解：

`z[i,r,d] = p[i,r,d] − mean_(r,d) p[i,r,d]`；
`a[i,r] = mean_d z[i,r,d]`；`b[i,d] = mean_r z[i,r,d]`；
`h[i,r,d] = z[i,r,d] − a[i,r] − b[i,d]`。

把 `D×Σ a²`、`R×Σ b²`、`Σ h²` 分别跨记录求和。三项严格相加为全部病例内 SS，无剩余项。它相当于保留病例×reader、病例×downstream 等效应，不是把上一节残差删去后重新归一化，也不是另一套模型预测。该补充分解与原始固定效应分析并列报告，两者名称和分母分开。

下表各占比的分母为**全部病例内概率变异**，最后一列为 reader−downstream 占比的配对差值，单位 pp。''')
add(table(['任务','reader 占比','downstream 占比','交互占比','reader−downstream'],[[CN[t],interval(r,'recordwise_reader_share'),interval(r,'recordwise_downstream_share'),interval(r,'recordwise_interaction_share'),interval(r,'recordwise_reader_minus_downstream_share')] for t in TASKS for r in [get(a2,task=t,grid='4x3')]]))
add('八个征象的 reader 占比为 80.3%–96.4%；四项风险的 downstream 占比分别为 53.8%、87.3%、93.5%、67.2%。十二项任务中，reader−downstream 的患者配对区间均保持相应方向：八征象为正，四风险为负。交互占比最高的是 ICU 14.6%，其次急诊危重 10.6%。')
add('![允许模块效应随病例变化的分解](A2_recordwise_decomposition.png)\n\n下方为 reader−downstream 占比差及患者配对区间；[PDF](A2_recordwise_decomposition.pdf)。')
add('''### 3.4 去掉历史 JEV-1.13 的敏感性结果

4×3 是需求文档指定的完整组合。已有输入一致性核对重点覆盖 JEV-1.14 和 Microsoft decision-1，因此另在同一支持集上保留这两个下游做 4×2 分解。两张表同时给出，避免历史版本决定结论。下表为逐病例分解占比点估计，完整区间和主固定效应的对应结果均在 CSV 中。''')
add(table(['任务','4×3 reader / downstream / 交互','4×2 reader / downstream / 交互'],[[CN[t]]+[' / '.join(pct(r['recordwise_'+k+'_share']) for k in ['reader','downstream','interaction']) for grid in ['4x3','4x2_audited'] for r in [get(a2,task=t,grid=grid)]] for t in TASKS]))
add('4×2 中，八个征象仍全部由 reader 占更大比例，四个风险仍全部由 downstream 占更大比例。各 12 组合的均值概率与 AUROC 另存 [A2_cell_means_and_auroc.csv](A2_cell_means_and_auroc.csv)，便于区分“改动多少”和“是否判得更好”。')
add('''## 4. 分析三：E2/E3 的配对跨模态证据对照

### 4.1 分析对象与计算方法

- **E2**：保留原始任务上下文与问题，把图像换成不同患者、同任务、相反标签的 donor 图像。
- **E3**：保留原始图像，在状态中增加不同患者、同任务、相反标签 donor 的真实胸片报告，同时按冻结规则增加报告字段的证据引用。不是 AI 生成报告，也不把 donor 身份或标签告知模型。
- 两者都以原 recipient 的金标准评分；因此低于 0.5 的 AUROC 表示相对于 recipient 标签的排序反转。
- Word 中第三节数处公式为空。本次将对比明确写为 **ΔAUROC=AUROC(E3)−AUROC(E2)**。负数表示在这组固定构造中，冲突报告条件的 recipient-label 排序更低。
- 使用五模型和各干预共同有效的 1863 条冻结支持集，逐任务使用同一 recipient 列表。E2/E3 的 donor 按原流程分别选择，E3 另要求 donor 有真实报告；本次没有更换 donor，也不把两条件当作内容强度完全相同的自然语言/视觉刺激。
- 同一患者重采样权重同时作用于 E2 与 E3，直接计算 Δ 的区间，不用两个独立 AUROC 区间相减。
- E3 的 `confidence=max(p,1−p)`，以 confidence≥0.9 定义高置信；错误仍以 `p≥0.5` 的预测与 recipient 标签比较。
- **高置信错误 / 全部记录**用于描述总体高置信错误负担；**错误 / 高置信记录**用于描述已高置信输出的错误比例。两种分母同时给出，并列出高置信样本数。

### 4.2 五模型逐任务全部结果

AUROC 和 Δ 不乘 100；Δ 后括号为 95% 配对区间。高置信相关列为百分比，完整区间见 CSV。''')
for m in MODELS:
    add('#### '+m)
    add(table(['征象','E2 AUROC','E3 AUROC','ΔAUROC [95% CI]','高置信数 / 全体','高置信错误 / 全体','错误 / 高置信'],[[CN[t],point(r,'E2_auroc'),point(r,'E3_auroc'),interval(r,'delta_auroc_E3_minus_E2',1,4),r['E3_high_conf_n']+' / '+r['n'],pct(r['E3_high_conf_error_all']),pct(r['E3_error_given_high_conf'])] for t in TASKS[:8] for r in [get(a3,task=t,model=m)]]))
add(table(['模型','Δ<0 的任务数','Δ 的区间完全<0','Δ 的区间完全>0'],[[m,sum(num(r,'delta_auroc_E3_minus_E2')<0 for r in a3 if r['model']==m),sum(num(r,'delta_auroc_E3_minus_E2_hi')<0 for r in a3 if r['model']==m),sum(num(r,'delta_auroc_E3_minus_E2_lo')>0 for r in a3 if r['model']==m)] for m in MODELS]))
add('JEV-1.14 的六个负向任务区间全部小于零；GPT 的六个负向任务中五个区间小于零，胸腔积液区间跨零。GPT 的心影增大 Δ 为正且区间大于零；JEV-1.14 同任务点估计为正但区间跨零。support devices 单列在每个模型表的最后一行，未被跨任务平均掩盖。')
add('![E2/E3 配对差异和 E3 高置信错误](A3_E2_E3_forest.png)\n\n左侧为 ΔAUROC，右侧为高置信错误占全部记录比例，均附 95% 患者区间。底部浅色区域标记 support devices；[PDF](A3_E2_E3_forest.pdf)。')
add('''### 4.3 JEV-1.14 与 GPT：干预效应和高置信错误的跨模型配对

第一项是 `[E3−E2]_JEV − [E3−E2]_GPT`，不是单个条件的 AUROC 差；第二项是 E3 高置信错误占全体比例的 JEV−GPT 差，单位 pp。''')
add(table(['征象','ΔAUROC 的跨模型差 [95% CI]','E3 高置信错误率差，pp [95% CI]'],[[CN[t],interval(r,'difference_in_delta',1,4),interval(r,'E3_high_conf_error_gap')] for t in TASKS[:8] for r in [get(c3,task=t,right='GPT')]]))
add('在全部八项任务上，JEV-1.14 的 E3 高置信错误占比均低于 GPT，对应配对区间均小于零。该指标与概率尺度相关，因此它描述固定置信阈值下的行为，不单独证明分类准确率优势。两者在若干征象上同时出现 recipient 排序反转，也不能把较少高置信错误写成已经抵抗了冲突报告。')
add('''## 5. 附表：复用现有四风险任务 OOF Platt

本表直接使用 `runs/error-calibration-analysis-20261017-v1/oof_predictions.restricted.json` 已有概率。它保持当时冻结的七模型 text 共同支持和折分配，属于历史校准结果的派生分析，不替换当前论文更新后的主表支持集，也不另行改变时间过滤口径。每格报告原始与校准后的 FN 数及 FNR；更完整的灵敏度、特异度、恢复比例和区间在 CSV 中。''')
add(table(['风险任务','模型','n / 阳性','原始 FN（FNR）','Platt FN（FNR）'],[[CN[r['task']],r['model'],r['n']+' / '+r['positive'],r['raw_fn']+'（'+pct(r['raw_fnr'])+'）',r['platt_fn']+'（'+pct(r['platt_fnr'])+'）'] for r in risk]))
add('''## 6. 复现、核验与文件索引

执行脚本：[analyze_additional_docx_20261105.py](../../scripts/analyze_additional_docx_20261105.py)；报告生成：[report_additional_docx_20261105.py](../../scripts/report_additional_docx_20261105.py)。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/analyze_additional_docx_20261105.py
python scripts/report_additional_docx_20261105.py
```

脚本只重建本报告目录的派生结果，不修改冻结预测。输入逐条结果和注册表在项目内读取，不复制原始影像、报告文本或患者明细到 Markdown。辅助支持集和 OOF 文件使用原标识的 SHA256 摘要。

已完成的核验：

1. 特征缓存、注册表、金标准、12 个 reader 下游预测、4 个 frozen reader 输入按已有清单 SHA256 核对。
2. E2/E3 通过既有加载器核验 JEV 原始成功响应、API 导出及映射；80 个条件/模型/任务 AUROC 点估计全部与此前五模型共同支持结果一致。
3. 加权、带并列分数的自写 AUROC 与 sklearn 对照；训练特异度阈值检查包含并列分数和所有阴性为 1 的情形。
4. 用已知加性效应和纯交互效应的构造数组核验方差分解；真实数据逐病例三分量之和与全部病例内平方和一致，主固定效应解释平方和不超过总平方和。
5. 全部胸片折外预测由患者一致的五折映射产生；200 个 Platt 拟合均收敛且斜率为正；完整阈值、训练特异度、训练/测试数量及回归参数保留在审计 CSV。
6. PNG 图已人工目视检查；全部图同时保存 PDF，便于后续论文排版。

核心文件如下。''')
files=[('A1_cxr_metrics.csv','40 个模型×征象的完整指标与区间'),('A1_field_completeness.csv','字段有效分母，逐模型逐任务'),('A1_paired_model_contrasts.csv','JEV 与其他四模型的配对灵敏度差'),('A1_fold_fit_audit.csv','200 个折拟合的阈值、特异度、Platt 参数'),('A1_reader_joint_completeness.csv','四 reader 的 14 字段完整性'),('A1_reader_joint_semantics.csv','同一联合输出路径的 32 个发现漏检/排序结果'),('A1_existing_risk_oof.csv','七模型×四风险，复用旧 OOF 的派生结果'),('A1_oof_predictions.hashed.jsonl.gz','逐条胸片折外预测与标识摘要，供本地复核'),('A2_variance_decomposition.csv','12 任务×两组下游范围；固定效应、逐病例效应、区间'),('A2_cell_means_and_auroc.csv','144 个单元格的概率均值及 AUROC'),('A3_E2_E3_paired.csv','40 个模型×任务的 E2/E3 配对和高置信错误'),('A3_between_model_paired.csv','32 个跨模型的干预差和高置信错误差'),('analysis_support.hashed.csv','三分析逐条支持集摘要，复查病例配对'),('fold_assignment_summary.json','旧折继承、新患者分配及折数量'),('verification.json','程序核验记录'),('manifest.json','输入路径、SHA256、输出 SHA256 与抽样规则')]
add(table(['文件','用途'],[[f'[{f}]({f})',desc] for f,desc in files]))
(OUT/'REPORT_ZH.md').write_text('\n'.join(p))

interpret='''# 补充分析的判读与论文组织建议

日期：2026-11-05。对应需求 `tmp/aditional—analyze.docx`。全部方法、分母、结果及图在 [REPORT_ZH.md](REPORT_ZH.md)，下面专门解释这些结果意味着什么，以及它们如何增强 MedDM-Bench 的论文论点。

## 1. 这轮最有价值的整体发现

现有结果已经能支持一条完整的分析线索：**MedDM-Bench 不只是比较答案是否正确，还能分辨输出结构、概率操作点、模块来源和冲突证据响应所对应的不同问题。**

三项分析的价值各不相同：

| 分析 | 实际分开的现象 | 最有力的证据 |
| --- | --- | --- |
| 字段完整与发现漏检 | 字段缺失、固定阈值造成的漏检、排序差异 | 联合 reader 的 14 字段均完整，但阳性仍会被判阴性；肺实变/肺水肿的大幅 JEV–GPT 灵敏度差在折外操作点调整后显著收缩 |
| reader–downstream | 概率整体偏移、具体病例对不同模块的敏感性 | 八个征象的病例内概率变化主要来自 reader，四个风险主要来自下游；保留两下游的对照结果方向不变 |
| E2/E3 | 反标签视觉输入、冲突报告，以及错误时的置信表达 | 多数征象的 E3 recipient 排序更低；support devices 保留不同响应；JEV/GPT 排序都可能反转，但高置信错误负担明显不同 |

这些是同一批已有预测中的受控行为对照。论文可以明确说评测能够定位上述差异；模型内部原因仍应写成具体行为解释，而不是直接宣布决策式/生成式架构的普遍定律。

## 2. 分析一：最重要的是拆开“没有字段”“判了阴性”和“没有排序信息”

### 2.1 联合报告的完整字段不保证固定阈值下检出阳性

四个 frozen reader 在 7515 个 case 上，每个 case 的 14 个概率字段都完整。每个 reader 合计 105210 个有效字段。直接检查同一联合输出中的 finding probability，GPT reader 对肺水肿 139 个阳性漏掉 99 个（FNR 71.2%），对肺实变 117 个阳性漏掉 62 个（53.0%）；support devices 的漏检则为 11/134（8.2%）。

因此有直接证据支持：**结构完整与发现检出必须分别评估。** 这与最初自由报告可能漏写内容的直觉相关，但本次观察更精确：字段已经存在，问题发生在该字段给出的概率及其决策阈值。

可用于论文的表述：

> 在完整的闭集输出中，字段覆盖与阳性检出仍是两个不同维度：相同的结构化接口可以同时获得完整字段和显著不同的发现漏检率。

如果使用英文简句 `Schema completeness does not imply finding completeness`，前后要明确 finding completeness 指参考标签阳性在给定操作点下被检出的比例，不能使读者误解为已经分析过自然语言报告的遗漏句子。

100% 是通过冻结检查后的最终可用输出，不承担“所有模型首次响应都能 100% 完成 schema”的含义。这个口径无需写成限制讨论，在实验定义中说清楚即可。

### 2.2 肺实变和肺水肿：原始 0.5 阈值放大了 JEV–GPT 差距

单问题 `text_image` 的五模型共同支持上：

| 任务 | 原始 JEV / GPT 灵敏度 | OOF90 JEV / GPT 灵敏度 | JEV−GPT 差的变化 |
| --- | --- | --- | --- |
| 肺实变 | 79.3% / 50.9% | 87.1% / 87.9% | +28.4 pp → −0.9 pp |
| 肺水肿 | 58.8% / 39.7% | 93.9% / 94.7% | +19.1 pp → −0.8 pp |

原始差值的患者区间分别为 [20.5,36.8] pp 和 [12.0,26.4] pp；调整后的区间为 [−4.8,2.8] 和 [−3.4,1.6] pp。这里不是证明了两个模型等效，而是清楚展示了原始漏检差异对操作点的依赖。

OOF Platt 提供另一种佐证：GPT 肺实变原有 57 个 FN，校准恢复 41 个、没有新增 FN；肺水肿原有 79 个 FN，恢复 68 个、没有新增 FN。JEV 同任务也分别恢复 10 和 42 个。校准未重新读取图像，恢复来自对已有概率的单调映射。

我认为这比“生成模型更容易漏发现”的笼统说法更有论文价值：**输出概率中可能已经保留了较好的排序信息，但未经验证的统一阈值会把它转成显著的临床漏检。** 这也能解释为什么只展示 AUROC 或只展示固定阈值准确率都不够。

这里必须把敏感性和特异度一起讲。OOF90 是训练折选阈值，测试特异度另报；Platt 的 0.5 操作点也不保证保持原来的特异度。结论是概率使用方式改变检出表现，不是校准免费消除了错误。

### 2.3 差异并非全部由阈值解释

肺不张在 OOF90 下，JEV 灵敏度为 71.0%，GPT 为 59.5%，配对差 +11.5 pp [5.0,18.1]；实际特异度约为 90.6% 和 89.9%。因此不能把所有征象的差异都统一解释为“概率偏移”。

气胸则说明方向也会改变：原始阈值下 JEV 19.2%、GPT 42.3%；OOF90 下为 80.8%、73.1%，调整后差值区间触及零。把原始结果写成某一模型类别先天更善于气胸感知，会忽略这一操作点变化。

其他生成模型也不呈现同一种模式。例如 Gemini 的 support devices 存在顶端分数并列：确定性阈值要满足训练特异度至少 90%，就只能高于 1，导致测试灵敏度为 0。这体现的是**有限概率分辨率对可实现操作点的约束**。它不意味着原始 AUROC 为零——该 AUROC 为 0.8002——也不能靠单调校准拆开原本相同的概率。

因此第一项分析的主张应当是：MedDM-Bench 能区分结构完整性、概率阈值和排序表现，而不是建立一种模型类别绝对更少漏检的结论。

## 3. 分析二：不同任务改变系统对 reader 与下游的依赖

### 3.1 按文档要求的固定效应分析应当完整保留

去掉记录固定差异后，三个跨记录固定效应回答的是“某个模块是否系统性地把概率整体推高或压低”。风险任务的 downstream 占已解释模块变异 87.6%–99.2%；征象中 reader 在 6/8 项的占比最大。

心影增大和肺实变是应当说明的两个例子：主固定效应表中 downstream 占比更大，但这套均值效应只分别解释全部病例内变异的 4.1% 和 5.2%。把这两项写成“具体病例主要受下游支配”会混淆分母；反过来，低解释比例也不等于 reader 没有影响。

这正是本轮同时报告解释比例的原因：**跨病例平均效应可能互相抵消，概率整体偏移与病例层面的影响是不同问题。**

### 3.2 逐病例正交分解形成了最清楚的模块差异

把 reader/downstream 效应保留到每条病例，再累计平方和后，结果非常一致：

- 八个征象的 reader 占全部病例内概率变异的 80.3%–96.4%；各任务 reader−downstream 占比差的患者区间都为正。
- 四项风险的 downstream 占比分别为：急诊危重 53.8%、72 小时返诊 87.3%、住院死亡 93.5%、24 小时后 ICU 67.2%；各任务对应差值区间都为负。
- 4×2 对照保留 JEV-1.14 和 Microsoft decision-1 后，十二个任务的方向全部不变。

我认为这足以作为论文的一个主要分析图：同一个 frozen structured reading 接口，在“判断胸片发现”和“预测后续风险”时，系统概率对不同模块有不同程度的依赖。图上八个征象和四个风险形成很清楚的分组，且每个任务都有配对区间支持。

可用于论文的表述：

> 在固定病例与结构化 reader 接口下，模块替换引起的输出变异呈现任务相关的分工：胸片发现主要随 reader 变化，后续临床风险主要随下游模型变化。

如果称为“感知与决策瓶颈分离”，应把瓶颈限定为本实验中**输出对模块替换的敏感环节**；平方和分解本身不保证替换占比最高的模块就必然带来最大的准确率提升。哪个 reader/下游组合判得更好，要连接原先 AUROC 交叉结果一起说明。本轮已把 144 个单元格的 AUROC 和均值概率附上。

### 3.3 为什么同时给两种分解

它们不是为了挑一个好看的答案，而是在回答两个不同层次的问题：

| 分解 | 具体问题 | 本轮主要结果 |
| --- | --- | --- |
| 跨记录固定效应，原文指定 | 哪个模块带来一致的整体概率偏移？ | 风险明显由下游固定效应主导，征象有任务差异；许多征象还有大量病例相关变化 |
| 逐病例效应，补充 | 对一个具体病例，改哪个模块导致更多概率变化？ | 八征象 reader 占优、四风险 downstream 占优，方向完整一致 |

建议正文以逐病例图表达模块替换依赖，明确方法名称；补充材料保留原文指定的固定效应表和解释比例。不能用逐病例结果冒充只含 reader/downstream 固定主效应的 ANOVA。

### 3.4 交互与临床上下文应如何判读

逐病例交互占比最高为 ICU 14.6%、急诊危重 10.6%，提示这两类任务中的 reader 与下游组合值得联合观察，但整个系统并不是普遍由交互主导。尤其删除历史 JEV-1.13 后，ICU 交互约 6.6%；因此应保留版本范围，避免把三下游特定结果推广成所有组合都需要精细匹配。

原文给出的一个候选解释是：效应较弱则意味着压缩损失、最终决策由临床上下文决定。本轮没有直接测到临床上下文的方差分量，也没有无损表示对照；固定效应解释比例低还可能来自跨病例抵消。因此不采用这一直接推论。现有结果已经能支持更具体、更扎实的模块依赖结论。

## 4. 分析三：冲突报告的影响按征象变化，错误置信表达也不同

### 4.1 配对区间强化了多数征象的报告冲突结果

JEV-1.14 和 GPT 都有 6/8 个征象满足 AUROC(E3)<AUROC(E2)。配对 bootstrap 后，JEV 的这六项区间全部小于零；GPT 五项小于零，胸腔积液跨零。

例如肺部阴影，JEV 的 E2/E3 AUROC 分别为 0.2557/0.0938，Δ=−0.1619 [−0.2202,−0.1036]；GPT 为 0.2380/0.1043，Δ=−0.1337 [−0.1986,−0.0708]。这说明在保留原图的情况下加入冲突报告，可以使 recipient-label 排序比直接换成反标签图像还低。

建议表述：

> 在这组固定的反标签证据构造中，冲突报告在多数征象上比反标签图像造成更低的 recipient-label 排序，展示了真实报告对原始视觉证据的强影响。

这句话把结论对应到实际干预。E3 增加了真实报告，E2 换了图像，两者并非严格等信息量的模态刺激；这点放在干预定义中说明即可，不必另扩成无关的限制讨论。

### 4.2 Support devices 是值得保留的主结果

该任务上：

| 模型 | E2 AUROC | E3 AUROC | E3−E2 [95% CI] |
| --- | --- | --- | --- |
| JEV-1.14 | 0.2894 | 0.7373 | +0.4479 [0.3864,0.5134] |
| GPT | 0.2344 | 0.7955 | +0.5611 [0.4889,0.6359] |

两者在 E3 中仍保留与 recipient 标签同向的区分能力，与多数其他征象形成鲜明区别。Gemini、GLM 在该任务也有正向 E3−E2，DeepSeek 则仍为负向。

因此更有内容的主张是：**冲突文本对视觉证据的影响具有征象与模型差异；某些任务下原图对应的判别信息仍被保留。** “所有模型都盲从报告”会抹掉这条结果。

为什么 support devices 不同？装置的视觉形态、报告表达、模型训练及 donor 报告内容都可能参与。现有概率结果能定位现象，不能直接选定某一种内部原因。可以将其作为行为观察，并与其他征象并排展示；无需补一个未经核验的因果故事。

### 4.3 一个新增的 JEV–GPT 对比：排序反转相近，错误置信程度不同

E3 中，两者在多数征象都会出现 recipient 排序反转，但 GPT 的高置信错误占全部记录比例，在八个任务上都高于 JEV；配对差值区间全部保持这个方向。

例如：

- 肺实变：JEV 21.1%，GPT 68.1%，JEV−GPT=−47.0 pp [−53.4,−40.6]。
- 肺水肿：41.9% 对 73.7%，差 −31.9 pp [−37.9,−26.0]。
- 肺部阴影：32.5% 对 69.0%，差 −36.6 pp [−42.5,−30.7]。
- Support devices：27.7% 对 42.4%，差 −14.8 pp [−20.3,−9.2]。

这正好补足了用户想要的跨模型机制行为对照：**受冲突证据影响时，判断方向和置信表达可以分离。** 排序受到影响，并不意味着两个模型以同样的确定程度表达错误。

解释时还要看“错误/高置信记录”这一列。以肺实变为例，JEV 的高置信输出虽然少，但其中错误比例为 100%；GPT 为 89.3%。因此 JEV 的总体高置信错误负担较低，不等于其一旦声称高置信就更可信，更不等于它已经成功识别了冲突。主张应当落在观察到的置信行为差异。

0.9 是共同的原始概率阈值。这一对比与第一项分析相呼应：模型概率位置不同，会影响高置信率。没有把 E3 单独重新校准，也没有用同一个模型对代表整个决策式/生成式类别。这样写仍能清楚突出具体模型的差异，而不把行为观察扩成架构因果定律。

## 5. 我建议怎样进入论文

这三项结果可以组成一个连续的分析章节，而不是三个互不相关的小实验。

1. **从输出到操作点**：字段完整仍会发生阈值漏检，且部分模型差距由操作点放大。用哑铃图与肺实变/水肿的配对结果说明为什么既要测格式、又要测概率和排序。
2. **从整体模型到模块来源**：用逐病例 reader/downstream 图说明 benchmark 能定位任务依赖的变化来源。八征象和四风险的分组是最直观的一张核心图；固定效应表与 4×2 对照放补充。
3. **从正常输入到冲突证据**：用 E2/E3 森林图并列展示报告冲突影响、support devices 的不同响应，以及高置信错误。模型不仅应在正常输入上比较，也应比较遇到冲突时怎样改变判断与置信表达。

可考虑的章节标题是“从输出概率到证据响应的行为分析”，英文可用 “From Output Probabilities to Evidence Response”。标题不需要预先宣布某一模型类别的机制优势。

对于正文篇幅，优先保留：reader/downstream 分解图、E2/E3 主图，以及第一项中最能说明问题的两个任务。所有模型、所有任务的完整数值已经保留在结果报告和 CSV，不需要靠隐藏不符合单一叙事的任务获得结论。

这轮无需新增推理即可提供上述证据；本次没有改稿。后续如果进入正文，建议把主张对准 MedDM-Bench 的分析能力：它能揭示单一分数看不见的操作点依赖、模块依赖和冲突响应，而不是把 benchmark 论文写成某个模型的架构机制证明。
'''
(OUT/'INTERPRETATION_ZH.md').write_text(interpret)
# Document hashes are updated after rendering, without hashing the manifest itself.
m=json.loads((OUT/'manifest.json').read_text())
hashfile=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
m['sources'][str(Path(__file__).relative_to(ROOT))]={'sha256':hashfile(Path(__file__)),'bytes':Path(__file__).stat().st_size,'verified_prior_pin':False}
m['outputs']={p.name:{'sha256':hashfile(p),'bytes':p.stat().st_size} for p in OUT.iterdir() if p.is_file() and p.name!='manifest.json'}
(OUT/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2)+'\n')
print('Written',OUT/'REPORT_ZH.md',OUT/'INTERPRETATION_ZH.md')
