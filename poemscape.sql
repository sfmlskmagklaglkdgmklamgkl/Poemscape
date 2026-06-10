/*
 Navicat Premium Data Transfer

 Source Server         : ruoyi
 Source Server Type    : MySQL
 Source Server Version : 80032
 Source Host           : localhost:3306
 Source Schema         : poemscape

 Target Server Type    : MySQL
 Target Server Version : 80032
 File Encoding         : 65001

 Date: 05/01/2026 10:29:21
*/

SET NAMES utf8mb4;
SET FOREIGN_KEY_CHECKS = 0;

-- ----------------------------
-- Table structure for achievements
-- ----------------------------
DROP TABLE IF EXISTS `achievements`;
CREATE TABLE `achievements`  (
  `id` int(0) NOT NULL AUTO_INCREMENT,
  `name` varchar(50) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NOT NULL COMMENT '成就名称，如：初出茅庐',
  `description` varchar(200) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NULL DEFAULT NULL COMMENT '成就描述',
  `icon_url` varchar(255) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NULL DEFAULT NULL COMMENT '成就图标',
  `required_points` int(0) NULL DEFAULT 0 COMMENT '解锁所需点数',
  PRIMARY KEY (`id`) USING BTREE
) ENGINE = InnoDB AUTO_INCREMENT = 6 CHARACTER SET = utf8mb4 COLLATE = utf8mb4_0900_ai_ci COMMENT = '成就元数据' ROW_FORMAT = Dynamic;

-- ----------------------------
-- Records of achievements
-- ----------------------------
INSERT INTO `achievements` VALUES (1, '初涉诗书', '累计获得100学习点数', NULL, 100);
INSERT INTO `achievements` VALUES (2, '略通文墨', '累计获得300学习点数', NULL, 300);
INSERT INTO `achievements` VALUES (3, '才高八斗', '累计获得800学习点数', NULL, 800);
INSERT INTO `achievements` VALUES (4, '诗词达人', '累计获得1500学习点数', NULL, 1500);
INSERT INTO `achievements` VALUES (5, '诗仙转世', '累计获得3000学习点数', NULL, 3000);

-- ----------------------------
-- Table structure for ai_roles
-- ----------------------------
DROP TABLE IF EXISTS `ai_roles`;
CREATE TABLE `ai_roles`  (
  `id` varchar(50) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL COMMENT '角色ID，如 libai',
  `name` varchar(50) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
  `description` varchar(255) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NULL DEFAULT NULL,
  `greeting` varchar(500) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NULL DEFAULT NULL,
  `avatar_seed` varchar(50) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NULL DEFAULT NULL,
  `placeholder` varchar(100) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NULL DEFAULT NULL,
  `suggestions` json NULL,
  PRIMARY KEY (`id`) USING BTREE
) ENGINE = InnoDB CHARACTER SET = utf8mb4 COLLATE = utf8mb4_unicode_ci ROW_FORMAT = Dynamic;

-- ----------------------------
-- Records of ai_roles
-- ----------------------------
INSERT INTO `ai_roles` VALUES ('boy', '书童', '博闻强识，耐心解答', '客官有礼，小生随时听候差遣。', '书童', '向书童提问...', '[\"李白的生平\", \"飞流直下三千尺下一句\", \"关于月亮的诗\"]');
INSERT INTO `ai_roles` VALUES ('libai', '李白', '豪放飘逸，诗仙太白', '人生得意须尽欢，莫使金樽空对月！来，与我对饮几杯？', '李白', '与太白对诗...', '[\"来首喝酒的诗\", \"评价一下杜甫\", \"蜀道难\"]');
INSERT INTO `ai_roles` VALUES ('liqingzhao', '李清照', '婉约才女，易安居士', '争渡，争渡，惊起一滩鸥鹭。你是来寻词的吗？', '李清照', '与易安居士谈词...', '[\"如梦令\", \"寻寻觅觅\", \"关于秋天的词\"]');
INSERT INTO `ai_roles` VALUES ('sushi', '苏轼', '豪放豁达，东坡居士', '竹杖芒鞋轻胜马，谁怕？一蓑烟雨任平生。', '苏轼', '与东坡聊聊美食...', '[\"赤壁怀古\", \"东坡肉的做法\", \"水调歌头\"]');

-- ----------------------------
-- Table structure for authors
-- ----------------------------
DROP TABLE IF EXISTS `authors`;
CREATE TABLE `authors`  (
  `id` int(0) NOT NULL AUTO_INCREMENT,
  `name` varchar(50) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
  `dynasty` varchar(20) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NULL DEFAULT NULL,
  `avatar` varchar(500) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NULL DEFAULT NULL COMMENT '头像URL',
  `category` varchar(20) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL COMMENT '所属大类',
  `created_at` timestamp(0) NULL DEFAULT CURRENT_TIMESTAMP(0),
  PRIMARY KEY (`id`) USING BTREE
) ENGINE = InnoDB AUTO_INCREMENT = 25 CHARACTER SET = utf8mb4 COLLATE = utf8mb4_unicode_ci ROW_FORMAT = Dynamic;

-- ----------------------------
-- Records of authors
-- ----------------------------
INSERT INTO `authors` VALUES (1, '李白', '唐', 'https://upload.wikimedia.org/wikipedia/commons/d/d3/Li_Bai.jpg', 'shi', '2026-01-04 21:41:14');
INSERT INTO `authors` VALUES (2, '杜甫', '唐', 'https://upload.wikimedia.org/wikipedia/commons/1/1a/Du_Fu.jpg', 'shi', '2026-01-04 21:41:14');
INSERT INTO `authors` VALUES (3, '王维', '唐', 'https://upload.wikimedia.org/wikipedia/commons/1/14/Wang_Wei.jpg', 'shi', '2026-01-04 21:41:14');
INSERT INTO `authors` VALUES (4, '白居易', '唐', 'https://upload.wikimedia.org/wikipedia/commons/0/0f/Bai_Juyi.jpg', 'shi', '2026-01-04 21:41:14');
INSERT INTO `authors` VALUES (5, '孟浩然', '唐', 'https://upload.wikimedia.org/wikipedia/commons/4/44/Meng_Haoran.jpg', 'shi', '2026-01-04 21:41:14');
INSERT INTO `authors` VALUES (6, '王昌龄', '唐', 'https://upload.wikimedia.org/wikipedia/commons/6/65/Wang_Changling.jpg', 'shi', '2026-01-04 21:41:14');
INSERT INTO `authors` VALUES (7, '岑参', '唐', 'https://upload.wikimedia.org/wikipedia/commons/2/2b/Cen_Shen.jpg', 'shi', '2026-01-04 21:41:14');
INSERT INTO `authors` VALUES (8, '高适', '唐', 'https://upload.wikimedia.org/wikipedia/commons/7/7a/Gao_Shi.jpg', 'shi', '2026-01-04 21:41:14');
INSERT INTO `authors` VALUES (9, '苏轼', '宋', 'https://upload.wikimedia.org/wikipedia/commons/2/23/Su_Shi.jpg', 'ci', '2026-01-04 21:41:14');
INSERT INTO `authors` VALUES (10, '辛弃疾', '宋', 'https://upload.wikimedia.org/wikipedia/commons/9/9e/Xin_Qiji.jpg', 'ci', '2026-01-04 21:41:14');
INSERT INTO `authors` VALUES (11, '李清照', '宋', 'https://upload.wikimedia.org/wikipedia/commons/e/e4/Li_Qingzhao.jpg', 'ci', '2026-01-04 21:41:14');
INSERT INTO `authors` VALUES (12, '柳永', '宋', 'https://upload.wikimedia.org/wikipedia/commons/3/39/Liu_Yong.jpg', 'ci', '2026-01-04 21:41:14');
INSERT INTO `authors` VALUES (13, '周邦彦', '宋', 'https://upload.wikimedia.org/wikipedia/commons/a/a5/Zhou_Bangyan.jpg', 'ci', '2026-01-04 21:41:14');
INSERT INTO `authors` VALUES (14, '秦观', '宋', 'https://upload.wikimedia.org/wikipedia/commons/6/69/Qin_Guan.jpg', 'ci', '2026-01-04 21:41:14');
INSERT INTO `authors` VALUES (15, '马致远', '元', 'https://upload.wikimedia.org/wikipedia/commons/9/9d/Ma_Zhiyuan.jpg', 'qu', '2026-01-04 21:41:14');
INSERT INTO `authors` VALUES (16, '关汉卿', '元', 'https://upload.wikimedia.org/wikipedia/commons/4/4c/Guan_Hanqing.jpg', 'qu', '2026-01-04 21:41:14');
INSERT INTO `authors` VALUES (17, '白朴', '元', 'https://upload.wikimedia.org/wikipedia/commons/0/0e/Bai_Pu.jpg', 'qu', '2026-01-04 21:41:14');
INSERT INTO `authors` VALUES (18, '张养浩', '元', 'https://upload.wikimedia.org/wikipedia/commons/3/36/Zhang_Yanghao.jpg', 'qu', '2026-01-04 21:41:14');
INSERT INTO `authors` VALUES (19, '郑光祖', '元', 'https://upload.wikimedia.org/wikipedia/commons/8/8f/Zheng_Guangzu.jpg', 'qu', '2026-01-04 21:41:14');
INSERT INTO `authors` VALUES (20, '乔吉', '元', 'https://upload.wikimedia.org/wikipedia/commons/f/f4/Qiao_Ji.jpg', 'qu', '2026-01-04 21:41:14');

-- ----------------------------
-- Table structure for chat_messages
-- ----------------------------
DROP TABLE IF EXISTS `chat_messages`;
CREATE TABLE `chat_messages`  (
  `id` bigint(0) UNSIGNED NOT NULL AUTO_INCREMENT,
  `session_id` bigint(0) UNSIGNED NOT NULL,
  `role` varchar(10) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL COMMENT 'user 或 ai',
  `type` varchar(20) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NULL DEFAULT 'text',
  `content` text CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NULL,
  `payload` json NULL,
  `created_at` timestamp(0) NULL DEFAULT CURRENT_TIMESTAMP(0),
  PRIMARY KEY (`id`) USING BTREE,
  INDEX `idx_session_id`(`session_id`) USING BTREE,
  CONSTRAINT `chat_messages_ibfk_1` FOREIGN KEY (`session_id`) REFERENCES `chat_sessions` (`id`) ON DELETE CASCADE ON UPDATE RESTRICT
) ENGINE = InnoDB AUTO_INCREMENT = 23 CHARACTER SET = utf8mb4 COLLATE = utf8mb4_unicode_ci ROW_FORMAT = Dynamic;

-- ----------------------------
-- Records of chat_messages
-- ----------------------------

-- ----------------------------
-- Table structure for chat_sessions
-- ----------------------------
DROP TABLE IF EXISTS `chat_sessions`;
CREATE TABLE `chat_sessions`  (
  `id` bigint(0) UNSIGNED NOT NULL AUTO_INCREMENT,
  `role_id` varchar(50) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
  `title` varchar(100) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NULL DEFAULT '新对话',
  `updated_at` timestamp(0) NULL DEFAULT CURRENT_TIMESTAMP(0) ON UPDATE CURRENT_TIMESTAMP(0),
  `dify_conversation_id` varchar(64) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NULL DEFAULT NULL,
  PRIMARY KEY (`id`) USING BTREE,
  INDEX `idx_role_id`(`role_id`) USING BTREE,
  CONSTRAINT `chat_sessions_ibfk_1` FOREIGN KEY (`role_id`) REFERENCES `ai_roles` (`id`) ON DELETE RESTRICT ON UPDATE RESTRICT
) ENGINE = InnoDB AUTO_INCREMENT = 8 CHARACTER SET = utf8mb4 COLLATE = utf8mb4_unicode_ci ROW_FORMAT = Dynamic;

-- ----------------------------
-- Records of chat_sessions
-- ----------------------------

-- ----------------------------
-- Table structure for check_ins
-- ----------------------------
DROP TABLE IF EXISTS `check_ins`;
CREATE TABLE `check_ins`  (
  `id` int(0) NOT NULL AUTO_INCREMENT,
  `user_id` int(0) NOT NULL,
  `check_in_date` date NOT NULL,
  `created_at` timestamp(0) NULL DEFAULT CURRENT_TIMESTAMP(0),
  PRIMARY KEY (`id`) USING BTREE,
  UNIQUE INDEX `unique_checkin`(`user_id`, `check_in_date`) USING BTREE COMMENT '每日每人只能签到一次',
  CONSTRAINT `check_ins_ibfk_1` FOREIGN KEY (`user_id`) REFERENCES `users` (`id`) ON DELETE RESTRICT ON UPDATE RESTRICT
) ENGINE = InnoDB AUTO_INCREMENT = 8 CHARACTER SET = utf8mb4 COLLATE = utf8mb4_0900_ai_ci COMMENT = '每日签到记录' ROW_FORMAT = Dynamic;

-- ----------------------------
-- Records of check_ins
-- ----------------------------

-- ----------------------------
-- Table structure for daily_tasks
-- ----------------------------
DROP TABLE IF EXISTS `daily_tasks`;
CREATE TABLE `daily_tasks`  (
  `id` int(0) NOT NULL AUTO_INCREMENT,
  `date` date NOT NULL,
  `poem_id` int(0) NOT NULL,
  `question_part` varchar(255) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NULL DEFAULT NULL,
  `answer_part` varchar(255) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NULL DEFAULT NULL,
  PRIMARY KEY (`id`) USING BTREE,
  UNIQUE INDEX `date`(`date`) USING BTREE
) ENGINE = InnoDB AUTO_INCREMENT = 2 CHARACTER SET = utf8mb4 COLLATE = utf8mb4_0900_ai_ci ROW_FORMAT = Dynamic;

-- ----------------------------
-- Records of daily_tasks
-- ----------------------------
INSERT INTO `daily_tasks` VALUES (1, '2025-12-28', 2, '大漠孤烟直', '长河落日圆');

-- ----------------------------
-- Table structure for plan_poems
-- ----------------------------
DROP TABLE IF EXISTS `plan_poems`;
CREATE TABLE `plan_poems`  (
  `plan_id` int(0) NOT NULL,
  `poem_id` int(0) NOT NULL,
  `order_index` int(0) NULL DEFAULT NULL,
  PRIMARY KEY (`plan_id`, `poem_id`) USING BTREE,
  INDEX `poem_id`(`poem_id`) USING BTREE,
  CONSTRAINT `plan_poems_ibfk_1` FOREIGN KEY (`plan_id`) REFERENCES `study_plans` (`id`) ON DELETE RESTRICT ON UPDATE RESTRICT,
  CONSTRAINT `plan_poems_ibfk_2` FOREIGN KEY (`poem_id`) REFERENCES `poems_lbz` (`id`) ON DELETE RESTRICT ON UPDATE RESTRICT
) ENGINE = InnoDB CHARACTER SET = utf8mb4 COLLATE = utf8mb4_0900_ai_ci ROW_FORMAT = Dynamic;

-- ----------------------------
-- Records of plan_poems
-- ----------------------------

-- ----------------------------
-- Table structure for poems
-- ----------------------------
DROP TABLE IF EXISTS `poems`;
CREATE TABLE `poems`  (
  `id` int(0) NOT NULL AUTO_INCREMENT,
  `category` varchar(20) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
  `tags` varchar(255) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NULL DEFAULT NULL,
  `title` varchar(100) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
  `dynasty` varchar(20) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NULL DEFAULT NULL,
  `author` varchar(50) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NULL DEFAULT NULL,
  `content` json NULL,
  `bg_char` char(1) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NULL DEFAULT NULL,
  `is_bookmarked` tinyint(1) NULL DEFAULT 0,
  `created_at` timestamp(0) NULL DEFAULT CURRENT_TIMESTAMP(0),
  PRIMARY KEY (`id`) USING BTREE
) ENGINE = InnoDB AUTO_INCREMENT = 26 CHARACTER SET = utf8mb4 COLLATE = utf8mb4_unicode_ci ROW_FORMAT = Dynamic;

-- ----------------------------
-- Records of poems
-- ----------------------------
INSERT INTO `poems` VALUES (1, 'shi', '边塞,爱国', '出塞', '唐', '王昌龄', '[\"秦时明月汉时关，\", \"万里长征人未还。\", \"但使龙城飞将在，\", \"不教胡马度阴山。\"]', '塞', 0, '2026-01-04 21:41:14');
INSERT INTO `poems` VALUES (2, 'shi', '山水,田园', '山居秋暝', '唐', '王维', '[\"空山新雨后，\", \"天气晚来秋。\", \"明月松间照，\", \"清泉石上流。\"]', '山', 1, '2026-01-04 21:41:14');
INSERT INTO `poems` VALUES (4, 'shi', '忧国', '春望', '唐', '杜甫', '[\"国破山河在，\", \"城春草木深。\", \"感时花溅泪，\", \"恨别鸟惊心。\"]', '国', 0, '2026-01-04 21:41:14');
INSERT INTO `poems` VALUES (5, 'shi', '送别', '送元二使安西', '唐', '王维', '[\"渭城朝雨浥轻尘，\", \"客舍青青柳色新。\", \"劝君更尽一杯酒，\", \"西出阳关无故人。\"]', '送', 0, '2026-01-04 21:41:14');
INSERT INTO `poems` VALUES (6, 'shi', '边塞', '走马川行', '唐', '岑参', '[\"君不见走马川行雪海边，\", \"平沙莽莽黄入天。\"]', '雪', 0, '2026-01-04 21:41:14');
INSERT INTO `poems` VALUES (7, 'shi', '边塞', '燕歌行', '唐', '高适', '[\"汉家烟尘在东北，\", \"汉将辞家破残贼。\"]', '燕', 0, '2026-01-04 21:41:14');
INSERT INTO `poems` VALUES (8, 'shi', '田园', '过故人庄', '唐', '孟浩然', '[\"故人具鸡黍，\", \"邀我至田家。\"]', '田', 0, '2026-01-04 21:41:14');
INSERT INTO `poems` VALUES (9, 'shi', '讽喻', '卖炭翁', '唐', '白居易', '[\"卖炭翁，\", \"伐薪烧炭南山中。\"]', '炭', 0, '2026-01-04 21:41:14');
INSERT INTO `poems` VALUES (10, 'ci', '豪放', '念奴娇·赤壁怀古', '宋', '苏轼', '[\"大江东去，\", \"浪淘尽，\", \"千古风流人物。\"]', '江', 1, '2026-01-04 21:41:14');
INSERT INTO `poems` VALUES (11, 'ci', '豪放', '水调歌头', '宋', '苏轼', '[\"明月几时有？\", \"把酒问青天。\"]', '月', 1, '2026-01-04 21:41:14');
INSERT INTO `poems` VALUES (12, 'ci', '豪放', '破阵子', '宋', '辛弃疾', '[\"醉里挑灯看剑，\", \"梦回吹角连营。\"]', '剑', 0, '2026-01-04 21:41:14');
INSERT INTO `poems` VALUES (13, 'ci', '婉约', '声声慢', '宋', '李清照', '[\"寻寻觅觅，\", \"冷冷清清，\", \"凄凄惨惨戚戚。\"]', '愁', 0, '2026-01-04 21:41:14');
INSERT INTO `poems` VALUES (14, 'ci', '婉约', '雨霖铃', '宋', '柳永', '[\"寒蝉凄切，\", \"对长亭晚。\"]', '雨', 0, '2026-01-04 21:41:14');
INSERT INTO `poems` VALUES (15, 'ci', '雅正', '兰陵王', '宋', '周邦彦', '[\"柳阴直，\", \"烟里丝丝弄碧。\"]', '柳', 0, '2026-01-04 21:41:14');
INSERT INTO `poems` VALUES (16, 'ci', '柔情', '鹊桥仙', '宋', '秦观', '[\"纤云弄巧，\", \"飞星传恨。\"]', '桥', 0, '2026-01-04 21:41:14');
INSERT INTO `poems` VALUES (17, 'qu', '思乡', '天净沙·秋思', '元', '马致远', '[\"枯藤老树昏鸦，\", \"小桥流水人家，\", \"古道西风瘦马。\"]', '秋', 1, '2026-01-04 21:41:14');
INSERT INTO `poems` VALUES (18, 'qu', '讽世', '山坡羊·潼关怀古', '元', '张养浩', '[\"峰峦如聚，\", \"波涛如怒。\"]', '关', 0, '2026-01-04 21:41:14');
INSERT INTO `poems` VALUES (19, 'qu', '人生', '折桂令', '元', '乔吉', '[\"人生到处知何似，\", \"应似飞鸿踏雪泥。\"]', '人', 0, '2026-01-04 21:41:14');
INSERT INTO `poems` VALUES (20, 'shi', '思乡,明月', '静夜思', '唐', '李白', '[\"床前明月光，\", \"疑是地上霜。\", \"举头望明月，\", \"低头思故乡。\"]', '夜', 0, '2026-01-04 22:08:20');
INSERT INTO `poems` VALUES (21, 'shi', '山水,行旅', '早发白帝城', '唐', '李白', '[\"朝辞白帝彩云间，\", \"千里江陵一日还。\", \"两岸猿声啼不住，\", \"轻舟已过万重山。\"]', '舟', 0, '2026-01-04 22:08:20');
INSERT INTO `poems` VALUES (22, 'shi', '山水,写景', '望庐山瀑布', '唐', '李白', '[\"日照香炉生紫烟，\", \"遥看瀑布挂前川。\", \"飞流直下三千尺，\", \"疑是银河落九天。\"]', '瀑', 0, '2026-01-04 22:08:20');
INSERT INTO `poems` VALUES (23, 'shi', '送别,友情', '赠汪伦', '唐', '李白', '[\"李白乘舟将欲行，\", \"忽闻岸上踏歌声。\", \"桃花潭水深千尺，\", \"不及汪伦送我情。\"]', '情', 0, '2026-01-04 22:08:20');
INSERT INTO `poems` VALUES (24, 'shi', '山水,隐逸', '独坐敬亭山', '唐', '李白', '[\"众鸟高飞尽，\", \"孤云独去闲。\", \"相看两不厌，\", \"只有敬亭山。\"]', '亭', 0, '2026-01-04 22:08:20');
INSERT INTO `poems` VALUES (25, 'shi', '送别,写景', '黄鹤楼送孟浩然之广陵', '唐', '李白', '[\"故人西辞黄鹤楼，\", \"烟花三月下扬州。\", \"孤帆远影碧空尽，\", \"唯见长江天际流。\"]', '帆', 0, '2026-01-04 22:08:20');

-- ----------------------------
-- Table structure for poems_lbz
-- ----------------------------
DROP TABLE IF EXISTS `poems_lbz`;
CREATE TABLE `poems_lbz`  (
  `id` int(0) NOT NULL AUTO_INCREMENT,
  `title` varchar(100) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NOT NULL,
  `author` varchar(50) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NOT NULL,
  `dynasty` varchar(50) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NOT NULL,
  `content` text CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NOT NULL,
  `translation` text CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NULL,
  `annotation` text CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NULL,
  `appreciation` text CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NULL,
  `audio_url` varchar(255) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NULL DEFAULT NULL,
  PRIMARY KEY (`id`) USING BTREE
) ENGINE = InnoDB AUTO_INCREMENT = 4 CHARACTER SET = utf8mb4 COLLATE = utf8mb4_0900_ai_ci ROW_FORMAT = Dynamic;

-- ----------------------------
-- Records of poems_lbz
-- ----------------------------
INSERT INTO `poems_lbz` VALUES (1, '蜀道难', '李白', '唐', '噫吁嚱，危乎高哉！\n蜀道之难，难于上青天！', '唉！好高啊，好危险啊！蜀道之难，简直难于上青天！...', '1. 噫吁嚱：蜀方言，惊叹声。\n2. 危：高。\n3. 蜀道：通常指连接关中和四川的道路。', '《蜀道难》是李白最富浪漫主义色彩的代表作。诗人以变幻莫测的笔法，生动地描绘了秦蜀道路上奇丽惊险的山川，既写出了蜀道的艰难，又写出了诗人对祖国山河的热爱。', NULL);
INSERT INTO `poems_lbz` VALUES (2, '使至塞上', '王维', '唐', '单车欲问边，属国过居延。\n征蓬出汉塞，归雁入胡天。\n大漠孤烟直，长河落日圆。\n萧关逢候骑，都护在燕然。', '轻车简从要视察边疆，要去的地方远过居延。像蓬草飘出汉塞，像归雁飞入胡天。浩瀚沙漠中孤烟直上，黄河边上落日正圆。', '1. 单车：轻车简从。\n2. 属国：典属国，指附属国。\n3. 征蓬：飘飞的蓬草。', '这首诗描绘了塞外奇特壮丽的风光，表现了诗人对边防将士的爱国热情。其中“大漠孤烟直，长河落日圆”两句，被王国维称为“千古壮观”的名句。', NULL);
INSERT INTO `poems_lbz` VALUES (3, '水调歌头', '苏轼', '宋', '明月几时有？把酒问青天...', NULL, NULL, NULL, NULL);

-- ----------------------------
-- Table structure for study_plans
-- ----------------------------
DROP TABLE IF EXISTS `study_plans`;
CREATE TABLE `study_plans`  (
  `id` int(0) NOT NULL AUTO_INCREMENT,
  `title` varchar(100) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NOT NULL,
  `description` varchar(255) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NULL DEFAULT NULL,
  `level` varchar(20) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NULL DEFAULT NULL,
  `icon_name` varchar(50) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NULL DEFAULT NULL,
  `color_hex` varchar(20) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NULL DEFAULT NULL,
  `total_count` int(0) NULL DEFAULT 0,
  PRIMARY KEY (`id`) USING BTREE
) ENGINE = InnoDB AUTO_INCREMENT = 4 CHARACTER SET = utf8mb4 COLLATE = utf8mb4_0900_ai_ci ROW_FORMAT = Dynamic;

-- ----------------------------
-- Records of study_plans
-- ----------------------------

-- ----------------------------
-- Table structure for study_tasks
-- ----------------------------
DROP TABLE IF EXISTS `study_tasks`;
CREATE TABLE `study_tasks`  (
  `id` int(0) NOT NULL AUTO_INCREMENT,
  `user_id` int(0) NOT NULL COMMENT '用户ID，对应报错缺失的字段',
  `title` varchar(255) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NOT NULL COMMENT '计划内容',
  `is_completed` tinyint(1) NULL DEFAULT 0 COMMENT '0:未完成, 1:完成',
  `created_at` datetime(0) NULL DEFAULT CURRENT_TIMESTAMP(0) COMMENT '创建时间',
  PRIMARY KEY (`id`) USING BTREE
) ENGINE = InnoDB AUTO_INCREMENT = 4 CHARACTER SET = utf8mb4 COLLATE = utf8mb4_0900_ai_ci ROW_FORMAT = Dynamic;

-- ----------------------------
-- Records of study_tasks
-- ----------------------------

-- ----------------------------
-- Table structure for user_achievements
-- ----------------------------
DROP TABLE IF EXISTS `user_achievements`;
CREATE TABLE `user_achievements`  (
  `id` int(0) NOT NULL AUTO_INCREMENT,
  `user_id` int(0) NOT NULL,
  `achievement_id` int(0) NOT NULL,
  `unlocked_at` timestamp(0) NULL DEFAULT CURRENT_TIMESTAMP(0),
  PRIMARY KEY (`id`) USING BTREE,
  INDEX `user_id`(`user_id`) USING BTREE,
  INDEX `achievement_id`(`achievement_id`) USING BTREE,
  CONSTRAINT `user_achievements_ibfk_1` FOREIGN KEY (`user_id`) REFERENCES `users` (`id`) ON DELETE RESTRICT ON UPDATE RESTRICT,
  CONSTRAINT `user_achievements_ibfk_2` FOREIGN KEY (`achievement_id`) REFERENCES `achievements` (`id`) ON DELETE RESTRICT ON UPDATE RESTRICT
) ENGINE = InnoDB AUTO_INCREMENT = 1 CHARACTER SET = utf8mb4 COLLATE = utf8mb4_0900_ai_ci COMMENT = '用户已获得的成就' ROW_FORMAT = Dynamic;

-- ----------------------------
-- Records of user_achievements
-- ----------------------------

-- ----------------------------
-- Table structure for user_progress
-- ----------------------------
DROP TABLE IF EXISTS `user_progress`;
CREATE TABLE `user_progress`  (
  `user_id` int(0) NOT NULL DEFAULT 1,
  `plan_id` int(0) NOT NULL,
  `poem_id` int(0) NOT NULL,
  `status` tinyint(0) NULL DEFAULT 0,
  `review_count` int(0) NULL DEFAULT 0,
  `last_study_time` timestamp(0) NULL DEFAULT CURRENT_TIMESTAMP(0) ON UPDATE CURRENT_TIMESTAMP(0),
  PRIMARY KEY (`user_id`, `plan_id`, `poem_id`) USING BTREE
) ENGINE = InnoDB CHARACTER SET = utf8mb4 COLLATE = utf8mb4_0900_ai_ci ROW_FORMAT = Dynamic;

-- ----------------------------
-- Records of user_progress
-- ----------------------------

-- ----------------------------
-- Table structure for user_stats
-- ----------------------------
DROP TABLE IF EXISTS `user_stats`;
CREATE TABLE `user_stats`  (
  `user_id` int(0) NOT NULL,
  `streak_days` int(0) NULL DEFAULT 0,
  `last_checkin_date` date NULL DEFAULT NULL,
  `total_mastered` int(0) NULL DEFAULT 0,
  PRIMARY KEY (`user_id`) USING BTREE
) ENGINE = InnoDB CHARACTER SET = utf8mb4 COLLATE = utf8mb4_0900_ai_ci ROW_FORMAT = Dynamic;

-- ----------------------------
-- Records of user_stats
-- ----------------------------

-- ----------------------------
-- Table structure for users
-- ----------------------------
DROP TABLE IF EXISTS `users`;
CREATE TABLE `users`  (
  `id` int(0) NOT NULL AUTO_INCREMENT COMMENT '用户ID',
  `username` varchar(50) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NOT NULL COMMENT '用户名',
  `password_hash` varchar(255) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NOT NULL COMMENT '密码哈希',
  `avatar_url` varchar(255) CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci NULL DEFAULT 'default_avatar.png' COMMENT '头像URL',
  `study_points` int(0) NULL DEFAULT 0 COMMENT '学习点数(用于排名)',
  `created_at` timestamp(0) NULL DEFAULT CURRENT_TIMESTAMP(0) COMMENT '注册时间',
  PRIMARY KEY (`id`) USING BTREE,
  UNIQUE INDEX `username`(`username`) USING BTREE
) ENGINE = InnoDB AUTO_INCREMENT = 48 CHARACTER SET = utf8mb4 COLLATE = utf8mb4_0900_ai_ci COMMENT = '用户基础信息表' ROW_FORMAT = Dynamic;

-- ----------------------------
-- Records of users
-- ----------------------------

SET FOREIGN_KEY_CHECKS = 1;
