export const site = {
  name:'Haoran Qian',
  chineseName:'钱皓冉',
  affiliation:'Computer Science @ HUST',
  email:'hrqian06@gmail.com',
  github:'https://github.com/AetherNoah',
  scholar:'',
  cv:'/cv.pdf',
  /** The header clock shows the time here. Change it if you move; nothing else names a city. */
  timeZone:'Asia/Shanghai',
  interests:['Generative AI','Embodied AI','Post-training'],
  heroPhotograph:{
    image:'/images/haoran-night.jpg',
    alt:'钱皓冉在夜晚的街头，戴眼镜，围黑白格围巾，黑色大衣上别着一枚银色小鸟胸针，身后是霓虹灯光',
    caption:'City lights, a warm scarf, and a small silver bird.',
  },
  /** Approximate campus coordinates, used as small typographic details. */
  places:{
    Shanghai:{coord:'31.02°N 121.43°E',zh:'上海'},
    Wuhan:{coord:'30.51°N 114.41°E',zh:'武汉'},
  } as Record<string,{coord:string;zh:string}>,
};
