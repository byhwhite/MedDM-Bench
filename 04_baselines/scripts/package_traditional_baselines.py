"""Build the reviewable supplement: aggregate CSV, LaTeX, methods, reproduction."""
from traditional_baselines_common import *
import shutil,zipfile,re,platform

DEST=ROOT/'deliverables/20261109/MedDMBench_Baseline_Supplement'
LABELS={'ed_critical':'ED critical','ed_return_72h':'72h return','inp_death':'In-hospital death','inp_icu_after_24h':'ICU after 24h',**{k:v for k,v in CXR.items()}}
DISPLAY={'JEV':'JEV-1.13','GPT':'GPT-6.1-sol','Gemini':'Gemini-3.5-Flash','DeepSeek':'DeepSeek-V4.1-Flash','GLM':'GLM-5.3-FlashX'}
ORDER=['Microsoft decision-1','JEV','JEV-1.14','GPT','Gemini','DeepSeek','GLM','Lingshu-32B','HuatuoGPT-Vision-34B','LR','CatBoost','DenseNet121-CheXpert']

def esc(s):
    return str(s).replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')

def tex_table(path,caption,label,headers,rows):
    width='l'+'r'*(len(headers)-1)
    lines=[r'\begin{table}[htbp]',r'\centering',r'\caption{'+caption+'}',r'\label{'+label+'}',r'\begin{adjustbox}{max width=\linewidth}',r'\begin{tabular}{'+width+'}',r'\toprule',' & '.join(map(esc,headers))+r' \\',r'\midrule']
    lines+=[' & '.join(map(esc,row))+r' \\' for row in rows]
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{adjustbox}',r'\end{table}']
    path.write_text('\n'.join(lines)+'\n')

def mdtable(headers,rows):
    return '\n'.join(['| '+' | '.join(map(str,headers))+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])

def main():
    assert json.loads((WORK/'verification.json').read_text())['status']=='passed'
    DEST.mkdir(parents=True,exist_ok=True)
    for d in ['results','tables','code','audit']: (DEST/d).mkdir(exist_ok=True)
    met=[]
    for part in ['risk','cxr']:met+=list(csv.DictReader((WORK/f'scores/{part}_metrics.csv').open()))
    idx={(r['panel'],r['task'],r['model'],r['metric']):r for r in met}
    def val(panel,task,model,metric):return float(idx[panel,task,model,metric]['estimate'])
    def cell(panel,task,model):
        if (panel,task,model,'auroc') not in idx:return '--'
        return f'{val(panel,task,model,"auroc"):.3f} / {val(panel,task,model,"brier"):.3f}'
    risk_models=[m for m in ORDER if ('table2a',RISK[0],m,'auroc') in idx]
    riskrows=[[DISPLAY.get(m,m)]+[cell('table2a',t,m) for t in RISK] for m in risk_models]
    cxr_models=[m for m in ORDER if ('table2c',next(iter(CXR)),m,'auroc') in idx]
    cxrrows=[[DISPLAY.get(m,m)]+[cell('table2c',t,m) for t in CXR] for m in cxr_models]
    cart_models=['CART-raw','CART-OOF','LR','CatBoost','JEV-1.14','GPT'];cartrows=[]
    for m in cart_models:
        r=idx['cart_matched','ed_critical',m,'auroc'];b=idx.get(('cart_matched','ed_critical',m,'brier'))
        cartrows.append([DISPLAY.get(m,m),f'{float(r["estimate"]):.3f} [{float(r["ci_low"]):.3f}, {float(r["ci_high"]):.3f}]',f'{float(b["estimate"]):.3f}' if b else '--'])
    calrows=[[DISPLAY.get(m,m)+(' (OOF Platt)' if m in ['GPT','JEV-1.14'] else '')]+[f'{val("risk_calibrated_reference",t,m,"brier"):.3f}' for t in RISK] for m in ['JEV-1.14','GPT','LR','CatBoost']]
    reader_models=['DenseNet121-CheXpert','GPT-reader','Gemini-reader','DeepSeek-reader','GLM-reader']
    readerrows=[[m]+[cell('image_only',t,m) for t in CXR] for m in reader_models]
    tex_table(DEST/'tables/risk_comparison.tex','Four risk tasks on the original Table 2a common supports (2074, 1044, 811, 804). Cells: AUROC / Brier. LR and CatBoost are task-supervised, patient-grouped five-fold OOF references; the other rows are frozen-model direct clinical-text inference. No hyperparameter selection uses held-out patients.','tab:baseline_risk',['Model']+[LABELS[t] for t in RISK],riskrows)
    tex_table(DEST/'tables/cxr_comparison.tex','Seven findings on the original Table 2c common supports (210, 185, 173, 205, 211, 189, 34). Cells: AUROC / Brier. DenseNet121 uses fixed CheXpert-only pretraining and image-only input; the other rows use clinical text plus the native image. Support devices is unsupported by this classifier.','tab:baseline_cxr',['Model']+list(CXR.values()),cxrrows)
    tex_table(DEST/'tables/cart_comparison.tex','ED criticality on 2053 common valid records with complete CART inputs. AUROC includes patient-cluster 95 percent intervals. CART-raw is a score, not a probability; CART-OOF fits the score-to-probability mapping using only training folds.','tab:baseline_cart',['Method','AUROC [95 percent CI]','Brier'],cartrows)
    tex_table(DEST/'tables/calibrated_reference.tex','Brier scores after accounting for the probability scale. JEV and GPT use the existing patient-OOF Platt predictions. LR and CatBoost use their new supervised OOF probabilities; all rows share the stated task supports.','tab:baseline_calibrated',['Model']+[LABELS[t] for t in RISK],calrows)
    tex_table(DEST/'tables/image_only_comparison.tex','Matched image-only comparison against frozen readers, using all seven finding-task cohorts (272, 265, 234, 278, 270, 251, 52). Cells: AUROC / Brier. Raw sigmoid classifier output is not remapped with XRV operating thresholds.','tab:baseline_image_only',['Model']+list(CXR.values()),readerrows)
    # Exact replacement inner tabular blocks for the author's current source.
    z=zipfile.ZipFile(ROOT/'tmp/CVPR2027_byh_MedDMBench.zip');original=z.read('paper/sections/results.tex').decode()
    for source,name,panel,models,tasks,nextra in [('main_clinical_text','table2a_replacement','table2a',['LR','CatBoost'],RISK,2),('main_findings_expanded','table2c_replacement','table2c',['DenseNet121-CheXpert'],list(CXR),1)]:
        pattern=r'% BEGIN table source: tables/'+source+r'\.tex\n(.*?)% END table source: tables/'+source+r'\.tex'
        match=re.search(pattern,original,re.S);assert match
        if panel=='table2a':
            addition=r'\midrule'+'\n'+r'\multicolumn{7}{l}{\textit{Task-supervised, patient-grouped OOF}} \\'+'\n'
        else:addition=r'\midrule'+'\n'
        for model in models:
            label='DenseNet121 (CheXpert-only; image-only)' if model.startswith('DenseNet') else model
            addition+=' & '.join([label]+[cell(panel,t,model) for t in tasks]+['---']*nextra)+r' \\'+'\n'
        block=match[1].replace(r'\bottomrule',addition+r'\bottomrule');(DEST/'tables'/f'{name}.tex').write_text(block)
    # Full aggregate outputs and audits only; no row-level clinical data or learned vocabulary.
    for p in sorted((WORK/'scores').glob('*.csv')):shutil.copy2(p,DEST/'results'/p.name)
    for p in [WORK/'input_manifest.json',WORK/'fold_audit.csv',WORK/'verification.json',WORK/'cart/audit.json',WORK/'cxr/completed.json',WORK/'scores/risk_manifest.json',WORK/'scores/cxr_manifest.json']:
        shutil.copy2(p,DEST/'audit'/(p.parent.name+'_'+p.name))
    audit=[]
    for t in RISK:audit+=list(csv.DictReader((WORK/'tabular'/t/'fit_audit.csv').open()))
    savecsv(DEST/'audit/tabular_fit_audit.csv',audit)
    scripts=['traditional_baselines_common.py','run_traditional_tabular.py','run_traditional_cxr.py','score_traditional_baselines.py','traditional_cxr_operating.py','verify_traditional_baselines.py','package_traditional_baselines.py']
    for name in scripts:shutil.copy2(ROOT/'scripts'/name,DEST/'code'/name)
    protocol='''本次补充回答三个问题：临床字段的监督预测能达到什么水平；专用视觉分类器与通用模型/reader如何比较；传统临床评分在急诊危重任务上的参照水平。最小配置全部完成：LR、CatBoost四风险，固定CheXpert-only DenseNet121七胸片征象，CART急诊危重。TabPFN、CatBoost＋reader、去向及ESI监督学习未纳入此次范围。

训练与比较规则：
- 每个风险任务独立训练，患者五折；保留既有风险校准患者的分折，新增患者按固定种子、与标签无关的顺序分配。同患者所有任务/记录保持同折。
- 使用冻结临床state中的信息：人口学、到院方式、生命体征、主诉，以及住院任务已有的入院信息、检验首末值/次数/异常标记、诊断、用药、病区。报告、图像、gold、任务答案、病例ID不进入表格特征。固定说明字段setting/time_anchor/observation_window_hours不作为特征。
- 年龄“89 or older”编码为年龄下界89及独立顶码标记，不当作精确年龄。CART中它明确属于≥70岁档。
- 数值列仅按训练折发现，训练折中位数填补并加缺失指示，按训练折均值和标准差标准化；类别做训练折one-hot，诊断/用药列表做multi-hot；主诉做训练折TF-IDF（1–2 gram，min_df=2，最多2000项，sublinear_tf）。未见类别/词项不新增列。LR和CatBoost共享此信息表示，CatBoost未使用其原生文本或类别编码。词表与列筛选仅由训练折决定；表示是固定预处理，不声称文本语义无损。
- LR：L2，C=1，lbfgs，max_iter=4000，tol=1e-7。CatBoost：500轮，depth=5，learning_rate=0.03，l2_leaf_reg=3，Logloss，每折seed=20261109+fold，4线程。参数事先固定；没有超参搜索、早停或根据结果选模型，因此无需额外调参验证集。每折约80%训练、20%测试，准确数量见fold_audit及fit_audit。
- 本次在当前固定评测队列内做监督OOF，不是外部训练后独立测试。原通用模型的直接推理与监督基线分组报告。新监督基线训练覆盖4766条风险记录，已有风险校准覆盖4733条共同有效记录；保留患者分折，在共同测试记录上比较，不声称训练支持完全相同。病例输入沿用作者冻结版本，未新作时间窗重建。近似平衡抽样下的Brier不解释为自然患病率部署概率。
- DenseNet121采用TorchXRayVision 1.5.7的densenet121-res224-chex，固定CheXpert-only权重，无本地微调。原图转8位灰度，XRV缩放到[-1024,1024]，中心正方形裁剪，skimage resize至224。输出用sigmoid(logits)，显式关闭默认op_norm重映射。权重SHA256见audit。仅映射七个有对应输出的征象，Support Devices不适用；没有换用包含MIMIC训练集的混合权重。
- CART使用年龄、呼吸频率、心率、舒张压。评分公式与MIMIC-IV-ED benchmark固定提交核对；年龄≥70给9分，55–69给4分；呼吸21–23/24–25/26–29/≥30给8/12/15/22分；心率110–139/≥140给4/13分；舒张压40–49/35–39/<35给4/6/13分，其余0分。输入缺失不补成正常值。2054条完整输入；主要模型共同有效2053条。CART-OOF仅用训练折拟合logistic(score)概率映射；原始CART不计算Brier。
- 2000次患者簇配对bootstrap，逐点95% percentile区间，不做多重校正；每次保留患者全部记录。区间固定已拟合OOF预测，不包含重新训练模型/校准器的不确定性。AUROC越高越好；AUPRC定义为average precision；Brier越低越好。
- 额外提供七征象的纯图像共同支持比较和OOF工作点表：raw 0.5、OOF Platt 0.5、训练负例达到≥90%特异度的阈值。OOF90同时报告测试折实际特异度。Platt用logit(p)，只为有限logit将端点裁到[1e-6,1-1e-6]；原始概率不裁剪。
'''
    riskhead=['模型']+[LABELS[t] for t in RISK];cxhead=['模型']+list(CXR.values())
    report='# MedDM-Bench 补充基线实验说明\n\n日期：2026-11-09。全部结果来自实际执行，未新增通用模型API调用。\n\n'+protocol
    report+='\n## 1. 四风险主比较：AUROC / Brier\n\n共同样本数依次2074、1044、811、804，与当前表2a一致。\n\n'+mdtable(riskhead,riskrows)
    report+='\n\nCatBoost在急诊危重上提供较强监督参照；四任务相对GPT的AUROC配对区间均包含零，因此不据点值称其全面胜出或与GPT等效。完整差值与区间见risk_paired.csv。Brier比较同时参考下表已有模型OOF校准结果，避免只把原始概率尺度差异解释成预测能力差异。\n\n## 2. 与现有OOF校准概率比较：Brier\n\n'+mdtable(riskhead,calrows)
    report+='\n\n## 3. CART急诊危重共同病例比较\n\n以下均为2053条相同记录。评分完整但GPT缺有效预测的记录不进入本表；全2054条评分结果另见risk_metrics.csv的cart_complete。\n\n'+mdtable(['模型','AUROC [95% CI]','Brier'],cartrows)
    report+='\n\nCART原始分数与跨折校准后的汇总AUROC可略有不同，因为各折学到的概率映射不同；这不改变原始评分基线定义。\n\n## 4. 主表胸片参照：AUROC / Brier\n\n共同样本数依次210、185、173、205、211、189、34，与当前表2c一致。分类器为image-only，其余模型为临床文本＋图像。\n\n'+mdtable(cxhead,cxrrows)
    report+='\n\n## 5. 同为image-only的分类器与冻结reader\n\n此表使用完整七征象队列（272、265、234、278、270、251、52），不能和上一表直接相减解释输入收益。\n\n'+mdtable(cxhead,readerrows)
    report+='\n\n完整工作点结果见cxr_operating.csv，配对差见cxr_operating_paired.csv；这些结果来自同一批冻结image-only输出，不混用直接图文校准结果。\n\n## 6. 论文放置与交付内容\n\n- 表1公开问答不变。表2a在现有模型之后加LR/CatBoost监督学习分组，去向及ESI填不适用。\n- 表2c加入CheXpert-only DenseNet121，明确image-only，Devices填不适用。\n- CART使用独立比较表，不能写进共享2074分母的行；主文可给一句结果引用补充表。\n- 表3保持四reader联合14字段漏检；分类器不参与该完整率统计。\n- S3加入监督基线和CART完整结果，S4加入image-only分类器/reader比较，S5加入工作点表，S9加入训练与实现说明。\n- tables/table2a_replacement.tex及table2c_replacement.tex为原稿对应内部表格块的替换文件；不自动改动作者ZIP。补充英文独立PDF见supplement.pdf。主文替换后需重新排版，未声称新增行后仍满足8页。\n- results/保留完整汇总CSV及配对区间；audit/保留验证、输入哈希、模型权重哈希和折数审计；code/提供复现脚本。包内不含病例文本、图片、逐例标签/预测、训练后模型或含病例词项的词表，这些保留在本地受限运行目录。\n\n## 7. 核验与运行入口\n\n核验包括患者不跨折、历史分折保持、40个训练模型的全部折外概率重放、各折特征处理重新拟合比对、原稿指标复现、CART全病例和阈值边界对照、加权AUROC/AP/Brier独立公式对照、胸片输出覆盖与权重哈希。具体数量见audit中的verification.json。\n\n复现说明见REPRODUCE.md。该包不独立携带受许可限制的数据，需在本项目已有数据环境中运行。\n'
    (DEST/'实验说明.md').write_text(report)
    (DEST/'SOURCES.md').write_text('''# 方法与软件来源

- CART实现参照：[MIMIC-IV-ED benchmark固定提交](https://github.com/nliulab/mimic4ed-benchmark/blob/091ed6f7ee6b94437766044cd38672fcdc504f52/Benchmark_scripts/helpers.py)，add_score_CART。来源文件SHA256记录于验证文件。
- [MIMIC-IV-ED benchmark论文](https://doi.org/10.1038/s41597-022-01782-9)。CART用于本任务的参照不代表原开发终点与本文终点完全相同。
- [TorchXRayVision权重定义与模型实现](https://github.com/mlmed/torchxrayvision/blob/main/torchxrayvision/models.py)。实际使用本地1.5.7版本和固定权重哈希。
- [CatBoost官方参数文档](https://catboost.ai/docs/en/references/training-parameters/)。实际版本1.2.8。
- [scikit-learn LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)。实际版本1.7.0。

GitHub权重与CART源码经gh-proxy.com下载；CatBoost经阿里云PyPI镜像安装。无临床数据上传。
''')
    (DEST/'REPRODUCE.md').write_text('''# 复现

脚本的ROOT由其所在scripts目录推导。将code内脚本放在本项目scripts目录（原项目已包含同版本）；默认输出runs/traditional-baselines-20261109-v1。

本次主要依赖：Python3.10、numpy1.24.4、scipy1.10.1、scikit-learn1.7.0、pandas2.3.0、joblib1.5.1、CatBoost1.2.8；图像推理使用envs/agent-seg中的torch2.5.1+cu124、torchvision0.20.1+cu124、TorchXRayVision1.5.7、scikit-image0.25.2。实际在CPU执行，未提交MLFlow任务。

输入与模型权重路径及SHA256见audit。CatBoost安装在运行目录deps，训练脚本显式使用它。重跑训练请先将WORK改为新的可写目录；prepare、评分等分析步骤使用同一WORK。不要删除或覆盖现有checkpoint。已有结果的verification可直接复跑。

```bash
OPENBLAS_NUM_THREADS=1 python scripts/traditional_baselines_common.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_traditional_tabular.py --task ed_critical
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_traditional_tabular.py --task ed_return_72h
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_traditional_tabular.py --task inp_death
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python scripts/run_traditional_tabular.py --task inp_icu_after_24h
OPENBLAS_NUM_THREADS=1 envs/agent-seg/bin/python scripts/run_traditional_cxr.py --threads 8
OPENBLAS_NUM_THREADS=1 python scripts/score_traditional_baselines.py --part risk
OPENBLAS_NUM_THREADS=1 python scripts/score_traditional_baselines.py --part cxr
OPENBLAS_NUM_THREADS=1 python scripts/traditional_cxr_operating.py
OPENBLAS_NUM_THREADS=1 python scripts/verify_traditional_baselines.py
OPENBLAS_NUM_THREADS=1 python scripts/package_traditional_baselines.py
```

在交付包目录运行`pdflatex -interaction=nonstopmode -halt-on-error supplement.tex`两次即可编译英文表格PDF。该PDF是独立补充说明，不是修改后的8页主论文。
''')
    doc=r'''\documentclass[10pt]{article}
\usepackage[margin=1.7cm]{geometry}
\usepackage{booktabs,graphicx,hyperref,adjustbox}
\title{MedDM-Bench: Additional Task-Specific Baselines}
\author{}
\date{9 November 2026}
\begin{document}
\maketitle
We add task-supervised logistic regression and CatBoost on four clinical risks, a fixed CheXpert-only DenseNet121 on seven findings, and the clinical Cardiac Arrest Risk Triage (CART) score on ED criticality. All reported numbers are from executed experiments. The original public-question comparison and joint-reader completeness table are unchanged.

\paragraph{Evaluation.} Risk models use five patient-grouped folds. Numeric imputation, scaling, categorical/multihot encoding and complaint TF--IDF are fitted on each training fold only. LR uses $C=1$; CatBoost uses 500 iterations, depth 5 and learning rate 0.03. Hyperparameters are fixed, with no held-out selection. These are supervised OOF references, distinct from frozen-model direct inference. Raw Brier comparisons are accompanied by existing OOF-calibrated model references. Intervals use 2,000 paired patient-cluster bootstrap samples with fitted OOF predictions held fixed.

\input{tables/risk_comparison}
\input{tables/calibrated_reference}
\clearpage
\paragraph{Clinical score.} CART inputs are available on 2,054 records. The matched model comparison contains 2,053 records. Missing inputs are not treated as normal measurements. CART-OOF maps the score to a probability using training-fold logistic calibration; raw CART has no Brier score.
\input{tables/cart_comparison}
\paragraph{Vision reference.} The classifier uses fixed CheXpert-only weights, an 8-bit grayscale input, XRV pixel normalization, square center cropping and resizing to 224 pixels. We evaluate raw sigmoid probabilities, explicitly disabling XRV operating-threshold remapping. It has no support-devices output. The matched image-only reader analysis is reported separately from the clinical-text-plus-image panel. Complete raw, Platt and OOF90 operating points and realized specificity are provided in the CSV files.
\input{tables/cxr_comparison}
\clearpage
\input{tables/image_only_comparison}
\paragraph{Reproducibility.} The package includes aggregate results, paired differences, fold audits, source hashes, LaTeX insertion blocks and executable scripts. Patient-level data and fitted vocabularies remain in the restricted local project. See the accompanying Chinese experimental report for the full feature and training protocol, and SOURCES.md for method references. This independent supplement is not a reflowed eight-page main paper.
\end{document}
'''
    (DEST/'supplement.tex').write_text(doc)
    (DEST/'README.md').write_text('''# 补充实验说明包

先读 **实验说明.md**，查看 **supplement.pdf**。`tables/`含可直接使用的LaTeX表格和原稿表2a/2c内部替换块；`results/`含完整指标与区间；`audit/`含执行核验；`code/`及`REPRODUCE.md`给出复现入口。

完成范围：LR＋CatBoost四风险、CheXpert-only DenseNet121七征象、CART急诊危重；另提供纯图像reader比较、工作点和已有OOF校准参照。未包含TabPFN及CatBoost＋reader扩展。未修改用户原始论文ZIP。
''')
    dump(DEST/'audit/delivery_build.json',dict(source_latex_sha256=sha(ROOT/'tmp/CVPR2027_byh_MedDMBench.zip'),run_directory=str(WORK),code_sha256={name:sha(DEST/'code'/name) for name in scripts},completed_scope=['LR_four_risks','CatBoost_four_risks','DenseNet121_CheXpert_seven_findings','CART_ED_critical'],patient_level_data_in_package=False))
    print(DEST)

if __name__=='__main__':main()
