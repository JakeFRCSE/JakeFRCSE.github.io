// get the ninja-keys element
const ninja = document.querySelector('ninja-keys');

// add the home and posts menu items
ninja.data = [{
    id: "nav-about",
    title: "about",
    section: "Navigation",
    handler: () => {
      window.location.href = "/";
    },
  },{id: "nav-blog",
          title: "blog",
          description: "",
          section: "Navigation",
          handler: () => {
            window.location.href = "/blog/";
          },
        },{id: "nav-projects",
          title: "projects",
          description: "",
          section: "Navigation",
          handler: () => {
            window.location.href = "/projects/";
          },
        },{id: "nav-repositories",
          title: "repositories",
          description: "Research repositories",
          section: "Navigation",
          handler: () => {
            window.location.href = "/repositories/";
          },
        },{id: "nav-cv",
          title: "CV",
          description: "",
          section: "Navigation",
          handler: () => {
            window.location.href = "/cv/";
          },
        },{id: "post-tracing-query-conditioned-attention-heads-in-in-context-learning",
        
          title: "Tracing Query-Conditioned Attention Heads in In-Context Learning",
        
        description: "Research notes on identifying and interpreting query-conditioned attention heads in transformer language models.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/execution-head/";
          
        },
      },{id: "post-zero-shot-inference-and-relation-vectors",
        
          title: "Zero-Shot Inference and Relation Vectors",
        
        description: "Applying the Function Vectors methodology to zero-shot inference and investigating why the relation vector fails on incorrectly answered examples.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/zero-shot_inference/";
          
        },
      },{id: "post-reproduction-of-geometry-of-truth",
        
          title: "Reproduction of Geometry of Truth",
        
        description: "Notes on reproducing &quot;Geometry of Truth&quot; with causal intervention and visualization.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/geometry-of-truth-reproduction/";
          
        },
      },{id: "post-reproduction-of-refusal-direction-in-llms",
        
          title: "Reproduction of Refusal Direction in LLMs",
        
        description: "Notes on reproducing &quot;Refusal in Language Models Is Mediated by a Single Direction&quot; with causal intervention on the residual stream.",
        section: "Posts",
        handler: () => {
          
            window.location.href = "/blog/2026/refusal-direction-reproduction/";
          
        },
      },{id: "books-the-godfather",
          title: 'The Godfather',
          description: "",
          section: "Books",handler: () => {
              window.location.href = "/books/the_godfather/";
            },},{id: "news-setting-up-my-personal-website",
          title: 'Setting up my personal website!',
          description: "",
          section: "News",},{id: "news-i-m-joining-mlai-lab-yonsei-as-a-research-intern",
          title: 'I’m joining MLAI Lab@Yonsei as a research intern!',
          description: "",
          section: "News",},{id: "news-one-paper-has-been-accepted-to-findings-of-emnlp-2026",
          title: 'One paper has been accepted to Findings of EMNLP 2026!',
          description: "",
          section: "News",},{id: "news-i-have-been-officially-accepted-to-the-m-s-program-at-yonsei-university",
          title: 'I have been officially accepted to the M.S. program at Yonsei University!',
          description: "",
          section: "News",},{id: "projects-query-conditioned-execution-heads",
          title: 'Query-Conditioned Execution Heads',
          description: "Investigating attention heads that combine task context and query information during in-context learning.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/execution-head/";
            },},{id: "projects-geometry-of-truth-in-llms",
          title: 'Geometry of Truth in LLMs',
          description: "Notes on reproducing “Geometry of Truth” with causal intervention and visualization.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/geometry-of-truth-reproduction/";
            },},{id: "projects-refusal-direction-in-llms",
          title: 'Refusal Direction in LLMs',
          description: "Reproduction of “Refusal in Language Models Is Mediated by a Single Direction” with causal interventions on the residual stream.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/refusal-direction-reproduction/";
            },},{id: "projects-zero-shot-inference-and-relation-vectors",
          title: 'Zero-Shot Inference and Relation Vectors',
          description: "Applying the Function Vectors methodology to zero-shot inference and investigating failure modes of the relation vector.",
          section: "Projects",handler: () => {
              window.location.href = "/projects/zero-shot-inference/";
            },},{id: "teachings-data-science-fundamentals",
          title: 'Data Science Fundamentals',
          description: "This course covers the foundational aspects of data science, including data collection, cleaning, analysis, and visualization. Students will learn practical skills for working with real-world datasets.",
          section: "Teachings",handler: () => {
              window.location.href = "/teachings/data-science-fundamentals/";
            },},{id: "teachings-introduction-to-machine-learning",
          title: 'Introduction to Machine Learning',
          description: "This course provides an introduction to machine learning concepts, algorithms, and applications. Students will learn about supervised and unsupervised learning, model evaluation, and practical implementations.",
          section: "Teachings",handler: () => {
              window.location.href = "/teachings/introduction-to-machine-learning/";
            },},{
        id: 'social-cv',
        title: 'CV',
        section: 'Socials',
        handler: () => {
          window.open("/assets/pdf/CV_Junhyeok_Park.pdf", "_blank");
        },
      },{
        id: 'social-email',
        title: 'email',
        section: 'Socials',
        handler: () => {
          window.open("mailto:%65%70%70%69%30%30%31%30%30%34@%67%6D%61%69%6C.%63%6F%6D", "_blank");
        },
      },{
        id: 'social-linkedin',
        title: 'LinkedIn',
        section: 'Socials',
        handler: () => {
          window.open("https://www.linkedin.com/in/junhyeok-park-609202253", "_blank");
        },
      },{
      id: 'light-theme',
      title: 'Change theme to light',
      description: 'Change the theme of the site to Light',
      section: 'Theme',
      handler: () => {
        setThemeSetting("light");
      },
    },
    {
      id: 'dark-theme',
      title: 'Change theme to dark',
      description: 'Change the theme of the site to Dark',
      section: 'Theme',
      handler: () => {
        setThemeSetting("dark");
      },
    },
    {
      id: 'system-theme',
      title: 'Use system default theme',
      description: 'Change the theme of the site to System Default',
      section: 'Theme',
      handler: () => {
        setThemeSetting("system");
      },
    },];
