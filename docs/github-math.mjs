// GitHub writes inline maths as $`…`$; mystmd parses it as inline maths whose
// value keeps the backticks. Strip them, so README sections included in the
// docs render the same maths on both sites.
const stripBackticks = {
  name: "github-inline-math",
  doc: "Drop the backticks of GitHub's $`…`$ inline maths.",
  stage: "document",
  plugin: (_opts, utils) => (tree) => {
    for (const node of utils.selectAll("inlineMath", tree)) {
      const match = /^`([\s\S]*)`$/.exec(node.value);
      if (match) node.value = match[1];
    }
  },
};

export default { name: "GitHub inline maths", transforms: [stripBackticks] };
