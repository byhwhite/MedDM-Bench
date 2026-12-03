# 图像交付实现内部契约

此文件仅开发协调，不进入交付。所有新代码在本目录，不改旧文件。真实 API/上传/密钥读取/安装禁止。中文说明与固定错误码，不输出临床原文。

## 公共 API（主 agent 实现）

`common.py`：`require(ok, code)` / `PortableError`、`sha(bytes)`、`hashfile(path)`、`jsonbytes(value)`（有序 orjson）、`decode_json(bytes)`（拒重复/nonfinite）、`read_json(path)`、`read_jsonl(path)`、`checked_path(path)`、`safe_child(root,relative)`、`disk_files(root)`、`write_bytes(path,data,exclusive=False,staging_root=None)`、`write_json(...)`、`utc()`、`native_modules(src)`、`parser_item(metadata,payload,native)`（针对含assets payload验证原生criteria，不调用旧三字段validator）、`parse_body(task,body,native,model=MODEL)` -> dict；返回形状最终同步。

`request_protocol.py`：
- 常量 `FORMAT='jev-vlm-image-tests-20261015-v1'`、`MODEL='jev-1.14.0'`、`ENDPOINT='https://api.typesafe.ai/v1/systemone'`、`NATIVE_FILES`。
- `base_input_sha256(state,question)` 复现旧ordered标准库JSON hash。
- `project_task(base_row, unit_id, case_uid, image_row, parser_metadata)` -> task。
- `payload_for(task)` -> 精确 state/model/questions/assets。
- `freeze_request(task, package)` -> dict，keys `json`（payload对象）、`body`（完整multipart bytes）、`content_type`、`body_sha256`、`body_bytes`、`image_hashes`（image_id→SHA）、`boundary`。boundary由unit与input hash固定推导。
- `validate_package(package, expected_manifest_sha256=None, *, allow_fixture=False, require_release=False)` -> SimpleNamespace `root,manifest,manifest_sha256,tasks`（ordered unit→task）,`images`（image_id→row）,`native`。
- `smoke_units(pkg)` -> unit id list（primitive×view）。
- `verify_delivery.py`：ZIP安全验收/研究端投影独立检查，主agent负责。
- `image_pipeline.py`：`process_image(source, destination)` -> dict `sha256,size_bytes,format,mode,width,height,processing`；processing含 source_sha256/source_bytes/source_width/source_height/source_mode/exif_orientation/operations。`inspect_image(path)`返回实际format/mode/width/height/size_bytes/sha256，检查baseline/metadata/完整解码/限额。负责主agent。

## 数据

task精确keys：`unit_id,arm_id,case_uid,image_ids,state,question,base_input_sha256,patch,input_sha256,parser_metadata`。unit格式u_32hex，case c_32hex，image i_32hex。arm固定text_image。image_ids一个元素；asset UUID由image_id的32hex转UUID，state新增 chest_radiograph_images=[{view:'AP'/'PA',image:UUID}]，payload.assets UUID→{type:'image',part:'file_'+32hex}。
patch精确记录新state字段及evidence_reference扩展，project_task负责构造。

image行精确keys：`image_id,path,sha256,size_bytes,format,mode,width,height,view,case_uids,processing`；path=`images/<image_id>.jpg`；case_uids无重复、顺序稳定。

manifest必需：`format,profile,model,endpoint,task_count,case_count,image_count,arms,primitive_counts,max_posts,source_binding,release,files`。profile=formal或synthetic。files为完整动态闭包 rel→{sha256,size_bytes}，不含manifest自身。release={status:'blocked'/'approved',basis:...}（详细证据可额外字段）。正式counts=10021/7515/7379；primitive=score1683/noul6663/choice1675。source_binding只有hash和版本，无原定位。允许增加聚合字段但不可缺必需。

package files：tasks.jsonl, image_manifest.jsonl, exclusions.jsonl（可空）,smokelist.json, README_ZH.md,requirements.txt,bootstrap.py,common.py,image_pipeline.py,request_protocol.py,portable_runner.py,verify_delivery.py,src/jev2llm_benchmark/<8files>,images/*.jpg,manifest.json。manifest files严格覆盖全部。

## runner API（runner agent实现）
`init_work(pkg, work, *, workers=32, max_posts=None)` -> dict（不读credential）；`run_work(pkg,work,*,smoke=False,max_posts=None,workers=None,transport=None)` -> dict。transport为合成注入，无网络；正式transport在run中才读安全环境key。`verify_work(pkg,work,read_only=True)` -> 聚合dict；`make_return(pkg,work,output)` -> dict；`status_work(pkg,work)` -> dict。先完整包offline验证，run require release approved、profile formal；tests注入transport可用synthetic。
单writer32threads；headers阻断信号优先于refill；stopH+eventseq；no retry/rounds；UNKNOWN consumes；atomicraw/staging；readonlyDB/WAL；return动态证据闭包。runner自行实现CLI并由bootstrap调用main。

## builder API（builder agent实现）
`build_bundle(out,archive=None,*,root=ROOT,...)`可为测试增加显式fixture参数，但正式CLI不可改正式分母/源锚。默认只构建本地package和技术回执，隐私无可信证据则release blocked、不生成标为可交付的目标ZIP；可用明确local-only名字技术ZIP验证但不可混淆。完整counts失败留exclusions和阻断回执，不静默修复。

## 依赖入口

`bootstrap.py`由builder agent实现，`PYTHONPATH= /usr/local/conda/bin/python -I -S -B bootstrap.py [--site-packages <可信dir>] <module> [args]`，只显式加可信site和自身代码目录，不处理.pth、不加数据cwd。模块入口集合固定。最小pin参照批准计划。主agent负责公共模块；builder和runner各自测试与README分工互不覆盖。
