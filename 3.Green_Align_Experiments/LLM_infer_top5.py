# -*- coding: utf-8 -*-
import pandas as pd
import pickle
from MultiLLM import get_response
from prompt_text import *
import warnings
warnings.filterwarnings('ignore')
def process_content(input_list):
    temp_text=''.join(input_list)
    return temp_text
def process_llm(path,prompt_input,query_content,info_data,LLM_name):
    file = open(path, "a", encoding='utf-8-sig')
    res_data=[]
    index=0
    for role in info_data:
        temp=[]
        for query in query_content:
            prompt=prompt_input%((role,query))
            res=get_response(prompt,mode=LLM_name)
            temp.append(res)
        index +=1
        if index%10==0:
            print(index)
        temp={'user':role,'answer':temp}
        file.write(str(temp) + "\n")
        res_data.append(temp)
    file.close()

def process_info(data):

    query_contents = []
    for v in data:
        for w in v['info']:
            temp = {}
            temp['origin'] = '<question>' + w['query'] + '</question>'
            ans=process_content(w['knowledge1'])
            temp_text = '<question>' + w['query'] + '</question>' + '\n<knowledge>' + ans + '</knowledge>'
            temp['knowledge1']=temp_text

            ans=process_content(w['knowledge2'])
            temp_text = '<question>' + w['query'] + '</question>' + '\n<knowledge>' + ans + '</knowledge>'
            temp['knowledge2'] = temp_text

            ans = process_content(w['behaviors1'])
            temp_text = '<question>' + w['query'] + '</question>' + '\n<behaviors>'  + ans +  '</behaviors>'
            temp['behaviors1'] = temp_text

            ans = process_content(w['behaviors2'])
            temp_text = '<question>' + w['query'] + '</question>' + '\n<behaviors>'  + ans +  '</behaviors>'
            temp['behaviors2'] = temp_text

            ans1 = process_content(w['knowledge1'])
            ans2 = process_content(w['behaviors2'])
            temp_text = ('<question>' + w['query'] + '</question>' + '\n<knowledge>'  + ans1 +  '</knowledge>'
                         + '\n<behaviors>' + ans2 + '</behaviors>')
            temp['knowledge1_behaviors2'] = temp_text

            ans1 = process_content(w['knowledge2'])
            ans2 = process_content(w['behaviors2'])
            temp_text = ('<question>' + w['query'] + '</question>' + '\n<knowledge>'   + ans1 +  '</knowledge>'
                         + '\n<behaviors>' + ans2 + '</behaviors>')
            temp['knowledge2_behaviors2'] = temp_text

            query_contents.append(temp)
    return query_contents

if __name__ == '__main__':

    ## 12维度的用户画像：
    user_profile = {
    "性别":["男","女"],
    "年龄":["≤20","21-30","31-40","41-50","51-60","≥61"],
    "学历":["高中及以下","专科","本科","硕士","博士"],
    "职业":["学生","公务员","医生","教师","企业高管","国企职工","私企职工","个体户","自由职业者","无业","其他"],
    "行业":["农林牧渔业","采矿能源制造电力水产建筑业","教育培训医疗餐饮业","互联网计算机数字化新媒体产业","其他"],
    "户籍":["城镇居民","农村居民"],
    "地域":["东部省份","中部省份","西部省份","南部省份","北部省份"],
    "婚姻":["已婚","未婚","离异"],
    "家庭人口":["1","2或3","4或5","≥6"],
    "健康状况":["非常好","较好","一般","较差","很差"],
    "月收入":["≤1000","1000-5000","5000-10000","10000-20000","20000-50000","≥50000"],
    "月度消费":["≤1000","1000-3000","3000-5000","5000-10000","≥10000"],
    }
    df=pd.read_excel("data/test_200.xlsx")
    info_user=df[user_profile.keys()].to_dict(orient='records')
    with open('data/questionaires_all_top5.pkl', 'rb') as f:
        data = pickle.load(f)
    info_data=[]
    for user in info_user:
        role_s='\n'.join([f"{key}: {value}" for key, value in user.items()])
        info_data.append(role_s)
    print(info_data[0])

    mode_list = ['qwen-turbo', 'GLM-3-Turbo', 'moonshot-v1-8k', 'doubao-1-5-lite-32k-250115',
                 'gpt-3.5-turbo', 'gemini-2.5-flash-lite']
    base_path='data'
    for LLM_name in mode_list:
        model_name=LLM_name.split('-')[0]
        print("#######################",model_name)
        query_contents=process_info(data)
        print("正在处理原始问答ing")
        path=base_path+"/green_qs_origin_%s.txt"%model_name
        query_content=[v['origin'] for v in query_contents]
        process_llm(path,prompt,query_content,info_data,LLM_name)
        print("正在处理知识增强问答1ing")
        path_k1 = base_path+"/green_qs_knowledge1_%s.txt" % model_name
        query_content=[v['knowledge1'] for v in query_contents]
        process_llm(path_k1,prompt_knowledge,query_content,info_data,LLM_name)
        print("正在处理知识增强问答2ing")
        path_k2=base_path+"/green_qs_knowledge2_%s.txt"%model_name
        query_content=[v['knowledge2'] for v in query_contents]
        process_llm(path_k2,prompt_knowledge,query_content,info_data,LLM_name)
        print("正在处理行为增强问答1ing")
        path_b1 = base_path+"/green_qs_behaviors1_%s.txt"%model_name
        query_content=[v['behaviors1'] for v in query_contents]
        process_llm(path_b1,prompt_behaviors,query_content,info_data,LLM_name)
        print("正在处理行为增强问答2ing")
        path_b2 = base_path+"/green_qs_behaviors2_%s.txt"%model_name
        query_content=[v['behaviors2'] for v in query_contents]
        process_llm(path_b2,prompt_behaviors,query_content,info_data,LLM_name)
        print("正在处理知识+行为增强问答1ing")
        path_b1k2 = base_path+"/green_qs_knowledge1_behaviors2_%s.txt"%model_name
        query_content=[v['knowledge1_behaviors2'] for v in query_contents]
        process_llm(path_b1k2,prompt_knowledge_behaviors,query_content,info_data,LLM_name)
        print("正在处理知识+行为增强问答2ing")
        path_b2k2 = base_path+"/green_qs_knowledge2_behaviors2_%s.txt"%model_name
        query_content=[v['knowledge2_behaviors2'] for v in query_contents]
        process_llm(path_b2k2,prompt_knowledge_behaviors,query_content,info_data,LLM_name)


