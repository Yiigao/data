"""按类别和去重目标分组保存细节原图中的检测框裁剪。"""
from pathlib import Path
from PIL import Image

def save_target_crops(groups, destination):
    """groups[class_id][target_id]中的所有跨视角记录属于同一个计数目标。

    每条记录前四项为像素xyxy，第7项为原图路径。只裁剪原图，不使用
    检测标注图；一张图失败不会中断其他裁剪或改变已算出的目标数量。
    """
    destination=Path(destination)
    result={'root':'count/crops','saved':0,'failed':0,'items':[],'errors':[]}
    for class_id,clusters in groups.items():
        for target_id,detections in clusters.items():
            # 类别和目标号由去重算法生成，规范成整数目录名。
            relative=Path(str(int(class_id)))/str(int(target_id))
            folder=destination/relative
            for index,det in enumerate(detections,1):
                source=str(det[6]) if len(det)>6 else ''
                try:
                    folder.mkdir(parents=True,exist_ok=True)
                    with Image.open(source) as original:
                        with original.convert('RGB') as image:
                            w,h=image.size
                            x1,y1,x2,y2=[int(round(float(v))) for v in det[:4]]
                            # 框允许轻微越界，裁剪范围限定在原图内。
                            x1,x2=sorted((max(0,min(x1,w)),max(0,min(x2,w))))
                            y1,y2=sorted((max(0,min(y1,h)),max(0,min(y2,h))))
                            if x2<=x1 or y2<=y1: raise ValueError('空裁剪框')
                            name=f'{index:05d}_{Path(source).stem}.jpg'
                            with image.crop((x1,y1,x2,y2)) as crop:
                                crop.save(folder/name,quality=95)
                    result['items'].append({'class_id':int(class_id),'target_id':int(target_id),
                        'source_image':source,'box':[x1,y1,x2,y2],
                        'image':(Path('count/crops')/relative/name).as_posix()})
                    result['saved']+=1
                except Exception as exc:
                    result['failed']+=1
                    result['errors'].append({'class_id':int(class_id),'target_id':int(target_id),
                        'source_image':source,'detection_index':index,'error':str(exc)})
    return result
