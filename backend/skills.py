from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Skill:
    name: str
    category: str
    aliases: tuple[str, ...] = ()
    related: tuple[str, ...] = ()
    display: str = ""

    # Returns the display name of the skill
    @property
    def label(self) -> str:
        return self.display or self.name.title()


# Creates one skill entry
def _s(name, category, aliases=(), related=(), display=""):
    return Skill(name, category, tuple(aliases), tuple(related), display)


SKILLS: list[Skill] = [
    _s("python", "language", ["python3", "py"], ["pandas", "numpy"], "Python"),
    _s("java", "language", [], ["kotlin", "c#"], "Java"),
    _s("c", "language", [], ["c++"], "C"),
    _s("c++", "language", ["cpp"], ["c"], "C++"),
    _s("c#", "language", ["csharp", "c sharp"], ["java"], "C#"),
    _s("sql", "language", [], ["mysql", "postgresql", "sqlite"], "SQL"),
    _s("javascript", "language", ["js", "ecmascript", "es6"], ["typescript", "react", "node.js"], "JavaScript"),
    _s("typescript", "language", [], ["javascript"], "TypeScript"),
    _s("go", "language", ["golang"], [], "Go"),
    _s("rust", "language", [], [], "Rust"),
    _s("kotlin", "language", [], ["java"], "Kotlin"),
    _s("swift", "language", [], [], "Swift"),
    _s("scala", "language", [], ["java", "spark"], "Scala"),
    _s("ruby", "language", [], [], "Ruby"),
    _s("php", "language", [], [], "PHP"),
    _s("bash", "language", ["shell scripting", "shell script", "shell"], ["linux"], "Bash / shell"),
    _s("matlab", "language", [], ["python"], "MATLAB"),
    _s("verilog", "hardware", ["systemverilog", "vhdl"], [], "Verilog / HDL"),
    _s("git", "tools", ["github", "gitlab", "version control"], [], "Git"),
    _s("linux", "tools", ["unix"], ["bash"], "Linux"),
    _s("docker", "tools", ["containers", "containerization"], ["kubernetes"], "Docker"),
    _s("kubernetes", "tools", ["k8s"], ["docker"], "Kubernetes"),
    _s("terraform", "tools", ["infrastructure as code"], [], "Terraform"),
    _s("ci/cd", "tools", ["cicd", "continuous integration", "github actions", "jenkins"], ["git"], "CI/CD"),
    _s("aws", "cloud", ["amazon web services", "ec2", "s3 bucket"], ["gcp", "azure"], "AWS"),
    _s("gcp", "cloud", ["google cloud", "google cloud platform"], ["aws", "azure"], "GCP"),
    _s("azure", "cloud", ["microsoft azure"], ["aws", "gcp"], "Azure"),
    _s("pandas", "data", [], ["python", "numpy"], "pandas"),
    _s("numpy", "data", [], ["python", "pandas"], "NumPy"),
    _s("spark", "data", ["pyspark", "apache spark"], ["hadoop", "hive"], "Spark"),
    _s("hadoop", "data", [], ["spark", "hive"], "Hadoop"),
    _s("hive", "data", [], ["hadoop", "sql"], "Hive"),
    _s("kafka", "data", ["apache kafka"], [], "Kafka"),
    _s("airflow", "data", ["apache airflow"], [], "Airflow"),
    _s("postgresql", "data", ["postgres"], ["sql", "mysql"], "PostgreSQL"),
    _s("mysql", "data", [], ["sql", "postgresql"], "MySQL"),
    _s("mongodb", "data", ["mongo"], [], "MongoDB"),
    _s("redis", "data", [], [], "Redis"),
    _s("power bi", "data", ["powerbi"], ["tableau", "excel"], "Power BI"),
    _s("tableau", "data", [], ["power bi"], "Tableau"),
    _s("machine learning", "ml", ["ml"], ["pytorch", "tensorflow", "scikit-learn", "deep learning"], "Machine learning"),
    _s("deep learning", "ml", [], ["pytorch", "tensorflow", "machine learning"], "Deep learning"),
    _s("pytorch", "ml", ["torch"], ["tensorflow", "deep learning"], "PyTorch"),
    _s("tensorflow", "ml", ["keras"], ["pytorch", "deep learning"], "TensorFlow"),
    _s("scikit-learn", "ml", ["sklearn", "scikit learn"], ["machine learning"], "scikit-learn"),
    _s("nlp", "ml", ["natural language processing"], ["machine learning", "llm"], "NLP"),
    _s("llm", "ml", ["llms", "large language model", "large language models", "generative ai"], ["nlp", "machine learning"], "LLMs"),
    _s("computer vision", "ml", [], ["deep learning", "machine learning"], "Computer vision"),
    _s("react", "web", ["react.js", "reactjs"], ["javascript", "typescript"], "React"),
    _s("node.js", "web", ["nodejs", "node js"], ["javascript", "typescript"], "Node.js"),
    _s("django", "web", [], ["python", "flask", "fastapi"], "Django"),
    _s("flask", "web", [], ["python", "django", "fastapi"], "Flask"),
    _s("fastapi", "web", [], ["python", "flask", "django"], "FastAPI"),
    _s("spring boot", "web", ["spring framework"], ["java"], "Spring Boot"),
    _s("rest api", "web", ["rest apis", "restful", "restful api", "restful apis", "rest"], ["flask", "fastapi", "django", "node.js", "spring boot"], "REST APIs"),
    _s("graphql", "web", [], ["rest api"], "GraphQL"),
    _s("html/css", "web", ["html", "css", "html5", "css3"], ["javascript", "react"], "HTML/CSS"),
    _s("data structures", "concept", ["data structure"], ["algorithms"], "Data structures"),
    _s("algorithms", "concept", ["algorithm"], ["data structures"], "Algorithms"),
    _s("object-oriented programming", "concept", ["oop", "object oriented", "object-oriented"], ["java", "c++", "python"], "Object-oriented programming"),
    _s("operating systems", "concept", ["operating system"], ["linux"], "Operating systems"),
    _s("distributed systems", "concept", [], ["kafka", "kubernetes"], "Distributed systems"),
    _s("unit testing", "concept", ["unit tests", "pytest", "junit"], ["test automation"], "Unit testing"),
    _s("test automation", "concept", ["automated testing", "test automation framework"], ["unit testing", "python"], "Test automation"),
    _s("debugging", "concept", [], [], "Debugging"),
    _s("agile", "concept", ["scrum", "kanban"], [], "Agile"),
    _s("embedded systems", "hardware", ["embedded system", "embedded software", "firmware", "rtos"], ["c", "c++"], "Embedded systems"),
    _s("wireless", "hardware", ["rf", "bluetooth", "wi-fi", "wifi", "5g", "lte"], [], "Wireless / RF"),
    _s("labview", "hardware", [], ["matlab", "test automation"], "LabVIEW"),
    _s("excel", "tools", ["microsoft excel"], ["power bi", "tableau"], "Excel"),
    _s("r language", "language", ["rstudio", "r programming"], ["python"], "R"),
    _s("julia", "language", [], ["python", "matlab"], "Julia"),
    _s("assembly language", "language", ["x86 assembly", "arm assembly", "risc-v assembly"], ["c", "c++"], "Assembly"),
    _s("solidity", "language", [], ["javascript"], "Solidity"),
    _s("dart", "language", [], ["flutter"], "Dart"),
    _s("database systems", "data", ["databases", "database management systems"], ["sql", "mysql", "postgresql"], "Databases"),
    _s("relational databases", "data", ["relational database", "rdbms"], ["sql", "mysql", "postgresql"], "Relational databases"),
    _s("nosql", "data", ["nosql databases", "non-relational databases"], ["mongodb", "redis"], "NoSQL"),
    _s("sqlite", "data", [], ["sql", "mysql"], "SQLite"),
    _s("oracle database", "data", ["oracle db", "pl/sql"], ["sql"], "Oracle Database"),
    _s("cassandra", "data", ["apache cassandra"], ["nosql", "mongodb"], "Cassandra"),
    _s("elasticsearch", "data", ["elastic search", "opensearch"], ["nosql"], "Elasticsearch"),
    _s("snowflake", "data", [], ["sql", "redshift"], "Snowflake"),
    _s("databricks", "data", [], ["spark"], "Databricks"),
    _s("redshift", "data", ["amazon redshift"], ["sql", "snowflake"], "Redshift"),
    _s("bigquery", "data", ["big query"], ["sql", "gcp"], "BigQuery"),
    _s("clickhouse", "data", [], ["sql"], "ClickHouse"),
    _s("dbt", "data", [], ["sql", "airflow"], "dbt"),
    _s("data pipelines", "data", ["data pipeline", "etl", "elt"], ["airflow", "spark"], "Data pipelines"),
    _s("data engineering", "data", [], ["data pipelines", "spark"], "Data engineering"),
    _s("data modeling", "data", ["data modelling", "schema design"], ["sql"], "Data modeling"),
    _s("data visualization", "data", ["data visualisation"], ["tableau", "power bi"], "Data visualization"),
    _s("data analysis", "data", ["data analytics"], ["pandas", "sql"], "Data analysis"),
    _s("big data", "data", [], ["spark", "hadoop"], "Big data"),
    _s("palantir foundry", "data", [], ["data pipelines"], "Palantir Foundry"),
    _s("statistics", "data", ["statistical analysis", "statistical modeling", "statistical modelling"], ["data analysis", "probability"], "Statistics"),
    _s("probability", "data", ["probability theory"], ["statistics"], "Probability"),
    _s("linear algebra", "concept", [], ["statistics", "machine learning"], "Linear algebra"),
    _s("causal inference", "data", [], ["statistics"], "Causal inference"),
    _s("a/b testing", "data", ["ab testing", "experimental design"], ["statistics"], "A/B testing"),
    _s("time series analysis", "data", ["time series", "time-series"], ["statistics", "forecasting"], "Time series analysis"),
    _s("forecasting", "data", [], ["statistics", "time series analysis"], "Forecasting"),
    _s("googletest", "tools", ["gtest"], ["unit testing", "c++"], "GoogleTest"),
    _s("reinforcement learning", "ml", [], ["machine learning", "deep learning"], "Reinforcement learning"),
    _s("imitation learning", "ml", ["behavior cloning"], ["reinforcement learning"], "Imitation learning"),
    _s("supervised learning", "ml", ["unsupervised learning"], ["machine learning"], "Supervised / unsupervised learning"),
    _s("neural networks", "ml", ["neural network"], ["deep learning", "pytorch", "tensorflow"], "Neural networks"),
    _s("transformer models", "ml", ["transformer architectures", "hugging face transformers", "hugging face"], ["llm", "pytorch"], "Transformer models"),
    _s("fine-tuning", "ml", ["fine tuning", "model fine-tuning"], ["llm", "pytorch"], "Fine-tuning"),
    _s("retrieval-augmented generation", "ml", ["retrieval augmented generation", "rag"], ["llm", "information retrieval"], "RAG"),
    _s("prompt engineering", "ml", [], ["llm"], "Prompt engineering"),
    _s("ai agents", "ml", ["agentic systems", "agentic workflows", "agent frameworks", "llm agents"], ["llm", "prompt engineering"], "AI agents"),
    _s("llm apis", "ml", ["openai api", "openai", "claude api", "gemini api"], ["llm"], "LLM APIs"),
    _s("langchain", "ml", ["llamaindex"], ["llm", "retrieval-augmented generation"], "LangChain"),
    _s("ai coding tools", "tools", ["ai coding assistants", "ai-assisted development tools", "ai tools", "ai-powered tools"], ["llm"], "AI coding tools"),
    _s("claude code", "tools", [], ["ai coding tools"], "Claude Code"),
    _s("github copilot", "tools", ["copilot"], ["ai coding tools"], "GitHub Copilot"),
    _s("chatgpt", "tools", [], ["ai coding tools", "llm"], "ChatGPT"),
    _s("embeddings", "ml", ["vector embeddings", "vector databases", "vector database", "faiss"], ["information retrieval"], "Embeddings"),
    _s("information retrieval", "ml", [], ["embeddings"], "Information retrieval"),
    _s("recommendation systems", "ml", ["recommender systems", "recommendation system"], ["machine learning", "information retrieval"], "Recommendation systems"),
    _s("anomaly detection", "ml", [], ["machine learning", "statistics"], "Anomaly detection"),
    _s("object detection", "ml", ["yolo"], ["computer vision"], "Object detection"),
    _s("image segmentation", "ml", ["semantic segmentation"], ["computer vision"], "Image segmentation"),
    _s("opencv", "ml", [], ["computer vision"], "OpenCV"),
    _s("signal processing", "ml", ["digital signal processing"], ["matlab"], "Signal processing"),
    _s("jax", "ml", [], ["pytorch", "tensorflow"], "JAX"),
    _s("cuda", "ml", ["gpu programming"], ["c++"], "CUDA"),
    _s("mlflow", "ml", [], ["mlops"], "MLflow"),
    _s("mlops", "ml", ["ml pipelines"], ["mlflow", "docker"], "MLOps"),
    _s("sagemaker", "ml", ["aws sagemaker"], ["aws", "mlops"], "SageMaker"),
    _s("model evaluation", "ml", [], ["machine learning"], "Model evaluation"),
    _s("distributed training", "ml", ["large-scale training"], ["pytorch", "distributed systems"], "Distributed training"),
    _s("weights and biases", "ml", ["weights & biases", "wandb"], ["mlflow"], "Weights & Biases"),
    _s("robotics", "hardware", [], ["ros", "control systems"], "Robotics"),
    _s("ros", "hardware", ["ros 2", "ros2", "robot operating system"], ["robotics", "c++"], "ROS"),
    _s("control systems", "hardware", ["control theory"], ["robotics", "matlab"], "Control systems"),
    _s("motion planning", "hardware", ["path planning"], ["robotics"], "Motion planning"),
    _s("sensor fusion", "hardware", [], ["robotics", "signal processing"], "Sensor fusion"),
    _s("sensors", "hardware", ["sensor technologies"], ["embedded systems"], "Sensors"),
    _s("simulink", "hardware", [], ["matlab"], "Simulink"),
    _s("microcontrollers", "hardware", ["microcontroller"], ["embedded systems", "arduino"], "Microcontrollers"),
    _s("arduino", "hardware", [], ["microcontrollers"], "Arduino"),
    _s("raspberry pi", "hardware", [], ["linux", "microcontrollers"], "Raspberry Pi"),
    _s("fpga", "hardware", ["fpgas"], ["verilog"], "FPGA"),
    _s("oscilloscopes", "hardware", ["oscilloscope"], ["electronics"], "Oscilloscopes"),
    _s("logic analyzers", "hardware", ["logic analyzer"], ["oscilloscopes"], "Logic analyzers"),
    _s("multimeters", "hardware", ["multimeter"], ["electronics"], "Multimeters"),
    _s("electronics", "hardware", [], ["embedded systems"], "Electronics"),
    _s("i2c", "hardware", ["i²c"], ["spi", "uart"], "I2C"),
    _s("spi", "hardware", [], ["i2c", "uart"], "SPI"),
    _s("uart", "hardware", [], ["i2c", "spi"], "UART"),
    _s("usb", "hardware", [], ["uart"], "USB"),
    _s("iot", "hardware", ["internet of things"], ["embedded systems"], "IoT"),
    _s("embedded linux", "hardware", ["yocto"], ["linux", "embedded systems"], "Embedded Linux"),
    _s("zephyr", "hardware", ["freertos"], ["embedded systems"], "Zephyr / FreeRTOS"),
    _s("bare-metal programming", "hardware", ["bare metal", "bare-metal"], ["embedded systems", "c"], "Bare-metal programming"),
    _s("hardware-in-the-loop", "hardware", ["hardware in the loop"], ["test automation"], "Hardware-in-the-loop"),
    _s("cloud computing", "cloud", ["cloud platforms", "cloud platform", "cloud infrastructure", "cloud technologies"], ["aws", "azure", "gcp"], "Cloud computing"),
    _s("infrastructure monitoring", "tools", ["systems monitoring", "observability"], ["grafana", "prometheus"], "Monitoring"),
    _s("grafana", "tools", [], ["prometheus"], "Grafana"),
    _s("prometheus", "tools", [], ["grafana"], "Prometheus"),
    _s("virtualization", "tools", ["server virtualization", "vmware"], ["docker", "linux"], "Virtualization"),
    _s("jira", "tools", [], ["agile"], "Jira"),
    _s("command line", "tools", ["command-line tools", "command line tools"], ["bash", "linux"], "Command line"),
    _s("selenium", "tools", ["playwright", "cypress"], ["test automation"], "Selenium"),
    _s("angular", "web", ["angularjs"], ["javascript", "typescript", "react"], "Angular"),
    _s("vue", "web", ["vue.js", "vuejs"], ["javascript", "react"], "Vue"),
    _s("next.js", "web", ["nextjs"], ["react"], "Next.js"),
    _s("redux", "web", [], ["react"], "Redux"),
    _s("express.js", "web", ["expressjs"], ["node.js"], "Express"),
    _s("nestjs", "web", ["nest.js"], ["node.js", "typescript"], "NestJS"),
    _s("ruby on rails", "web", ["rails framework"], ["ruby"], "Ruby on Rails"),
    _s("tailwind css", "web", ["tailwind"], ["html/css"], "Tailwind CSS"),
    _s("front-end development", "web", ["front-end", "frontend", "front end", "front-end frameworks", "frontend development"], ["javascript", "react", "html/css"], "Front-end development"),
    _s("back-end development", "web", ["back-end", "backend", "back end", "backend development", "back-end services"], ["node.js", "rest api"], "Back-end development"),
    _s("full-stack development", "web", ["full-stack", "full stack"], ["front-end development", "back-end development"], "Full-stack development"),
    _s("web development", "web", ["web applications"], ["javascript", "html/css"], "Web development"),
    _s("microservices", "web", ["service-oriented architecture"], ["rest api", "docker"], "Microservices"),
    _s("api design", "web", ["apis", "third-party apis"], ["rest api"], "APIs"),
    _s("d3.js", "web", ["d3js", "d3"], ["data visualization", "javascript"], "D3.js"),
    _s("android development", "web", ["android", "android sdk", "jetpack compose"], ["kotlin", "java"], "Android"),
    _s("ios development", "web", ["ios", "swiftui"], ["swift"], "iOS"),
    _s("mobile development", "web", [], ["android development", "ios development"], "Mobile development"),
    _s("react native", "web", [], ["react"], "React Native"),
    _s("flutter", "web", [], ["dart"], "Flutter"),
    _s("unity engine", "tools", ["unity3d"], ["c#"], "Unity"),
    _s("unreal engine", "tools", [], ["c++"], "Unreal Engine"),
    _s("computer networking", "concept", ["networking concepts", "network programming", "network protocols"], ["tcp/ip"], "Computer networking"),
    _s("tcp/ip", "concept", ["tcp", "udp"], ["computer networking"], "TCP/IP"),
    _s("dns", "concept", [], ["computer networking"], "DNS"),
    _s("cybersecurity", "concept", ["information security", "network security", "application security"], ["computer networking"], "Cybersecurity"),
    _s("computer architecture", "concept", [], ["operating systems", "assembly language"], "Computer architecture"),
    _s("compilers", "concept", ["compiler"], ["computer architecture"], "Compilers"),
    _s("concurrency", "concept", ["multithreading", "multi-threading", "multi-threaded", "threading"], ["operating systems"], "Concurrency"),
    _s("systems programming", "concept", ["low-level programming", "kernel development", "driver development"], ["c", "c++", "rust"], "Systems programming"),
    _s("memory management", "concept", [], ["systems programming"], "Memory management"),
    _s("performance optimization", "concept", ["performance tuning", "profiling"], ["algorithms"], "Performance optimization"),
    _s("design patterns", "concept", ["software design patterns"], ["object-oriented programming"], "Design patterns"),
    _s("system design", "concept", ["software architecture", "software design"], ["distributed systems"], "System design"),
]

SKILL_BY_NAME: dict[str, Skill] = {s.name: s for s in SKILLS}

_AMBIGUOUS = {"go", "rest", "py", "ml", "rf", "shell", "containers", "swift", "react"}

_ENGLISH_NEXT = r"(?:to|through|on|ahead|the|a|an|for|with|from|into|about|over|up|out|back|live|fast|quickly|well|and\s+respond)"

_LEFT_GUARD = r"(?<![\w+#.\-])"
_RIGHT_GUARD = r"(?![\w+#\-])(?!\.\w)"

_PREV_TECH_WORD = r"(?:in|with|using|and|or|like|including|as|of|via|plus|use)"


# Finds an ambiguous word only when it is used as a technology
def _ambiguous_hit(alias: str, text: str) -> bool:
    body = re.escape(alias)
    for m in re.finditer(_LEFT_GUARD + body + _RIGHT_GUARD, text, re.IGNORECASE):
        before = text[: m.start()].rstrip(" \t")
        after = text[m.end():]
        in_list = before.endswith((",", "/", "(", ";", ":", "\n")) or before == ""
        if not in_list:
            prev_word = re.search(r"([A-Za-z]+)$", before)
            in_list = bool(prev_word and re.fullmatch(_PREV_TECH_WORD, prev_word.group(1), re.IGNORECASE))
        english = re.match(rf"\s+{_ENGLISH_NEXT}\b", after, re.IGNORECASE)
        list_after = re.match(r"\s*(?:,|/|\)|\bor\b|\band\b)", after, re.IGNORECASE)
        if (in_list or list_after) and not english:
            return True
    return False


# Escape an alias so that its spaces and hyphens also match each other
def _flexible(alias: str) -> str:
    parts = re.split(r"([\s\-]+)", alias)
    out = []
    for part in parts:
        if part and re.fullmatch(r"[\s\-]+", part):
            out.append(r"[\s\-]+" if " " in part else r"[\s\-]?")
        else:
            out.append(re.escape(part))
    return "".join(out)


# Builds the pattern that matches a skill name
def _plain_matcher(alias: str) -> re.Pattern:
    return re.compile(_LEFT_GUARD + _flexible(alias) + _RIGHT_GUARD, re.IGNORECASE)


_PLAIN: dict[str, list[tuple[str, re.Pattern | None]]] = {}
for _skill in SKILLS:
    entries = []
    for _alias in (_skill.name, *_skill.aliases):
        if _alias in _AMBIGUOUS:
            entries.append((_alias, None))
        else:
            entries.append((_alias, _plain_matcher(_alias)))
    _PLAIN[_skill.name] = entries


# True if `text` mentions the skill (or any alias) in a technical sense
def mentions(skill_name: str, text: str) -> bool:
    for alias, pattern in _PLAIN[skill_name]:
        if pattern is None:
            if _ambiguous_hit(alias, text):
                return True
        elif pattern.search(text):
            return True
    return False


# Canonical names of all skills mentioned in `text`, sorted
def find_skills(text: str) -> list[str]:
    return sorted(s.name for s in SKILLS if mentions(s.name, text))


# Returns the display name for a skill
def label(skill_name: str) -> str:
    skill = SKILL_BY_NAME.get(skill_name)
    return skill.label if skill else skill_name
