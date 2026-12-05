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
    image:'/images/haoran-portrait.jpg',
    alt:'钱皓冉乘船时的生活留影',
    caption:'Keep this moment, for later.',
  },
  instaxPhotograph:{
    image:'/images/haoran-polaroid.webp',
    alt:'钱皓冉在复古时光邮局举着拍立得，相机屏幕里是另一张自己的照片',
  },
  /** Approximate campus coordinates, used as small typographic details. */
  places:{
    Shanghai:{coord:'31.02°N 121.43°E',zh:'上海'},
    Wuhan:{coord:'30.51°N 114.41°E',zh:'武汉'},
  } as Record<string,{coord:string;zh:string}>,
};
