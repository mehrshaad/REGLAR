import config
from utils import parse_arguments

args = parse_arguments()
dataset = args.dataset
llm_provider = args.llm_provider
llm_model = args.llm_model
mode = args.mode
create_chromadb = args.create_chromadb
hard_strict = args.hard_strict
partial_match = args.partial_match
print_updates = args.print_updates
config.PRINT_UPDATES = print_updates

# --depth: "conv" (adaptive, default) stays a string; "1".."4" become int.
depth = args.depth if args.depth == 'conv' else int(args.depth)

# --question-count rewrites the dataset's count in place so every path
# builder downstream (questions file, results dir, experiment log) agrees
# without threading the value through each call site.
if args.question_count:
    config.DATA_MAP[dataset]['questions']['count'] = args.question_count
