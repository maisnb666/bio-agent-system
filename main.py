import os
from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI

# ==========================================
# 0. 环境与模型配置
# ==========================================
# 填入你申请到的或正在使用的模型 API Key
os.environ["OPENAI_API_KEY"] = "your-api-key-here"
# 也可以配置使用其他兼容 OpenAI 接口的大模型（如本地部署的开源模型）
# os.environ["OPENAI_API_BASE"] = "https://api.your-provider.com/v1"

# 初始化大模型 (作为 Agent 的大脑)
llm = ChatOpenAI(
    model="gpt-4-turbo-preview", # 可替换为你实际使用的模型名称
    temperature=0.2 # 科学计算需要较低的温度以保证结果的严谨性
)

# ==========================================
# 1. 定义多 Agent 角色 (Agents)
# ==========================================

# Agent 1: 负责脏数据清洗和特征提取
data_parser_agent = Agent(
    role='生信多组学数据解析专家',
    goal='高效清洗基因组和蛋白质组原始数据，提取出有价值的序列特征和突变位点。',
    backstory='你是一个拥有10年经验的生物信息学专家，擅长使用 Python 和 R 处理复杂的基因测序(NGS)数据。你总是能从海量的噪音数据中找到关键的基因序列。',
    verbose=True,
    allow_delegation=False,
    llm=llm
)

# Agent 2: 负责核心的深度学习与长链推理
protein_reasoning_agent = Agent(
    role='Cas蛋白结构与效能推理专家',
    goal='基于清洗后的序列特征，推理并预测潜在 Cas 蛋白的靶向编辑效能，并提出优化改造建议。',
    backstory='你是一位顶尖的计算生物学家，精通 AlphaFold 等蛋白质结构预测模型。你擅长通过长逻辑链分析序列与功能的映射关系，发现自然界中未知的 CRISPR 蛋白。',
    verbose=True,
    allow_delegation=False, # 专心做推理，不委托任务
    llm=llm
)

# Agent 3: 负责闭环验证和结果输出
validation_agent = Agent(
    role='实验验证与策略评估专家',
    goal='对推理出的候选蛋白进行多维度评估，剔除高脱靶风险的假阳性结果，输出最终的实验测试清单。',
    backstory='你是实验室的 PI (Principal Investigator)，极其严谨。你负责把关所有的计算预测结果，确保它们在湿实验(Wet Lab)中具有高成功率和安全性。',
    verbose=True,
    allow_delegation=True, # 如果发现数据不合理，可以打回给前面的 Agent 重新分析
    llm=llm
)

# ==========================================
# 2. 定义工作流任务 (Tasks)
# ==========================================

# 模拟输入的用户原始数据需求
raw_biological_data_input = """
目标：寻找一种能在极端高温环境下工作的类 Cas12 蛋白。
原始数据片段输入：检测到3组未知的嗜热菌宏基因组序列，存在潜在的 CRISPR-Cas 基因座。
序列特征：GC含量偏高，存在明显的重复序列区（CRISPR array）。
"""

task1_parse_data = Task(
    description=f'分析以下原始输入数据，清洗并提取出核心的序列特征和可能包含 Cas 蛋白的开放阅读框(ORF)。\n数据: {raw_biological_data_input}',
    expected_output='一段结构化的 JSON 数据，包含清洗后的有效序列、GC含量分析结果和候选 ORF 列表。',
    agent=data_parser_agent
)

task2_predict_efficacy = Task(
    description='接收生信专家的解析结果，针对候选 ORF 进行蛋白结构推理。预测这些蛋白的切割活性、PAM 序列偏好，并评估其在高温环境下的结构稳定性。',
    expected_output='一份详细的预测报告，包含每个候选蛋白的活性评分(0-100)、PAM 偏好预测，以及高温稳定性的逻辑推演过程。',
    agent=protein_reasoning_agent
)

task3_validate_and_report = Task(
    description='审查预测报告。结合现有的生物学常识，筛除脱靶率可能过高的序列。最后，生成一份包含 Top 3 候选蛋白的最终实验验证指南。',
    expected_output='最终输出：一份科研级的 Markdown 格式报告，包含“最佳候选蛋白列表”、“预期实验风险提示”和“下一步湿实验(克隆与表达)的操作建议”。',
    agent=validation_agent
)

# ==========================================
# 3. 组装多 Agent 协同网络 (Crew)
# ==========================================

bio_research_crew = Crew(
    agents=[data_parser_agent, protein_reasoning_agent, validation_agent],
    tasks=[task1_parse_data, task2_predict_efficacy, task3_validate_and_report],
    process=Process.sequential, # 采用顺序执行模式，模拟数据流转
    verbose=True # 打印协同过程
)

# ==========================================
# 4. 启动自动化工作流
# ==========================================
if __name__ == "__main__":
    print("🚀 开始执行多 Agent 生信自动化分析工作流...")
    result = bio_research_crew.kickoff()
    
    print("\n==============================================")
    print("🏆 最终的 Agent 协同输出成果：")
    print("==============================================")
    print(result)